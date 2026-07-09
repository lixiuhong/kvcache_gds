#!/usr/bin/env python3
"""Batch-read a KV cache pool and measure read bandwidth.

Reads every page recorded in the manifest (whole-page reads, one I/O per page)
into a GPU (--cufile) or host buffer, in page-id order by default. Reports
aggregate read bandwidth and per-page latency (min / median / p99 / max).

GPU path uses cuFile (GPUDirect Storage): NVMe -> GPU memory, no host bounce.
Host path uses os.pread into a numpy buffer.

Examples
--------
# read everything back, GPU-Direct, verify content
python -m bench.read_kv \\
    --pool /mnt/nvme/kv/pool.bin \\
    --manifest /mnt/nvme/kv/manifest.json --cufile --verify

# sample 10 GiB of random reads, 3 repeats
python -m bench.read_kv ... --cufile --shuffle --max-gib 10 --repeat 3
"""
from __future__ import annotations

import argparse
import random
import statistics
import time

from gds_kvcache.cufile_backend import CuFileBackend, has_cufile
from gds_kvcache.host_backend import HostBackend
from gds_kvcache.manifest import Manifest
from gds_kvcache.page import PageLayout
from gds_kvcache.pool import PagedPool

GIB = 1024**3


def _latency_stats(times):
    if not times:
        return None
    s = sorted(times)
    n = len(s)
    med = statistics.median(s)
    p99 = s[min(n - 1, int(n * 0.99))]
    return {"min": s[0], "med": med, "p99": p99, "max": s[-1]}


def main(argv=None):
    p = argparse.ArgumentParser(description="Batch-read a KV cache pool and measure bandwidth.")
    p.add_argument("--pool", default="pool.bin")
    p.add_argument("--manifest", default="manifest.json")
    p.add_argument("--cufile", action="store_true", help="use CuFileBackend (GPU-Direct-Storage)")
    p.add_argument("--shuffle", action="store_true", help="read pages in random order")
    p.add_argument("--seed", type=int, default=0, help="rng seed for --shuffle")
    p.add_argument("--max-gib", type=float, default=0.0,
                   help="cap total bytes read (0 = read everything)")
    p.add_argument("--warmup-pages", type=int, default=8,
                   help="read this many pages before timing (warm-up, not counted)")
    p.add_argument("--repeat", type=int, default=1, help="repeat the full read N times")
    p.add_argument("--verify", action="store_true",
                   help="verify each page's page_id signature after reading")
    p.add_argument("--layers", type=int, default=32)
    p.add_argument("--kv-heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32", "fp8"])
    args = p.parse_args(argv)

    layout = PageLayout(args.layers, args.kv_heads, args.head_dim, args.dtype)
    page_bytes = layout.page_bytes

    if args.cufile:
        if not has_cufile():
            raise SystemExit("--cufile requested but libcufile.so not available; "
                             "install GPUDirect Storage (nvidia-fs) on a Linux+GPU host.")
        backend = CuFileBackend()
        gpu = True
    else:
        backend = HostBackend()
        gpu = False

    manifest = Manifest.load(args.manifest)
    if not manifest.requests:
        raise SystemExit(f"manifest {args.manifest} has no requests; run bench.write_kv first.")

    pool = PagedPool.open(backend, args.pool, page_bytes, manifest.live_pages())

    # Flatten all live pages into a read order. (sorted = sequential; good for BW.)
    page_ids = sorted(manifest.live_pages())
    if args.shuffle:
        rng = random.Random(args.seed)
        rng.shuffle(page_ids)

    max_pages = len(page_ids)
    if args.max_gib > 0:
        cap = int(args.max_gib * GIB / page_bytes)
        max_pages = min(max_pages, cap)

    pages_to_read = page_ids[:max_pages]
    total_bytes = len(pages_to_read) * page_bytes

    print(f"backend={type(backend).__name__} gpu={gpu}")
    print(f"page_bytes={page_bytes} ({page_bytes / 1024:.0f} KiB)")
    print(f"pages in pool={pool.num_pages}  pages to read={len(pages_to_read)} "
          f"({total_bytes / GIB:.2f} GiB)  order={'shuffle' if args.shuffle else 'sequential'}")
    print(f"verify={args.verify} repeat={args.repeat} warmup={args.warmup_pages}")

    from bench._buf import AlignedBuf
    buf = AlignedBuf(page_bytes, gpu=gpu)
    try:
        buf._reg = backend.register_buf(buf.ptr, page_bytes)
    except Exception as e:
        print(f"(warn) register_buf failed: {e}")
        buf._reg = None

    try:
        # Warm-up (not timed)
        for pid in pages_to_read[: args.warmup_pages]:
            pool.read_region(pid, 0, buf.ptr, page_bytes)

        repeat_bws = []
        all_latencies = []
        for rep in range(args.repeat):
            t0 = time.perf_counter()
            lat = []
            for pid in pages_to_read:
                ts = time.perf_counter()
                pool.read_region(pid, 0, buf.ptr, page_bytes)
                lat.append(time.perf_counter() - ts)
                if args.verify and not buf.verify_page(pid):
                    raise RuntimeError(
                        f"verify failed at page_id={pid} (repeat {rep}): "
                        "signature mismatch — wrong page or wrong offset."
                    )
            t1 = time.perf_counter()
            dt = t1 - t0
            bw = total_bytes / dt / GIB if dt > 0 else 0.0
            repeat_bws.append(bw)
            all_latencies.extend(lat)
            st = _latency_stats(lat) or {}
            print(f"[repeat {rep + 1}/{args.repeat}] {total_bytes / GIB:.2f} GiB in "
                  f"{dt:.2f}s -> {bw:.2f} GiB/s  "
                  f"latency(us): min={st.get('min', 0) * 1e6:.1f} "
                  f"med={st.get('med', 0) * 1e6:.1f} p99={st.get('p99', 0) * 1e6:.1f} "
                  f"max={st.get('max', 0) * 1e6:.1f}")

        print("-" * 60)
        if len(repeat_bws) > 1:
            print(f"read BW over {len(repeat_bws)} repeats: "
                  f"mean={statistics.mean(repeat_bws):.2f} GiB/s "
                  f"min={min(repeat_bws):.2f} max={max(repeat_bws):.2f}")
        else:
            print(f"read BW = {repeat_bws[0]:.2f} GiB/s")
        if args.verify:
            print("VERIFY: OK")
    finally:
        if buf._reg is not None:
            try:
                backend.deregister_buf(buf._reg)
            except Exception:
                pass
        pool.close()


if __name__ == "__main__":
    main()
