#!/usr/bin/env python3
"""Write ~N GiB of paged KV cache to a local NVMe pool file.

Writes whole pages (page = 64 tokens; size = layout.page_bytes) in the
library's paged format and records each request's page list in the manifest.
Page content is a deterministic pattern tagged with the page_id so the reader
can verify correctness.

GPU path (--cufile): allocates a page-sized GPU buffer (torch), registers it
with cuFileBufRegister, and issues one cuFileWrite per page (GPU -> NVMe, no
host bounce). Host path (default): numpy buffer + os.pwrite.

Run the default 200 GiB size on the server, NOT on a laptop. Use a small
--size-gib for sanity checks.

Examples
--------
# 200 GiB, real-ish config, GPU-Direct-Storage write to NVMe
python -m bench.write_kv \\
    --pool /mnt/nvme/kv/pool.bin \\
    --manifest /mnt/nvme/kv/manifest.json \\
    --size-gib 200 --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16 --cufile

# tiny laptop-safe sanity check (host path)
python -m bench.write_kv --size-gib 0.01 --layers 2 --kv-heads 4 --head-dim 128
"""
from __future__ import annotations

import argparse
import time

from gds_kvcache.cufile_backend import CuFileBackend, has_cufile
from gds_kvcache.host_backend import HostBackend
from gds_kvcache.manifest import Manifest, RequestMeta
from gds_kvcache.page import PAGE_TOKENS, PageLayout
from gds_kvcache.pool import PagedPool

GIB = 1024**3


def main(argv=None):
    p = argparse.ArgumentParser(description="Write ~N GiB of paged KV cache to NVMe.")
    p.add_argument("--pool", default="pool.bin")
    p.add_argument("--manifest", default="manifest.json")
    p.add_argument("--size-gib", type=float, default=200.0, help="target size in GiB (default 200)")
    p.add_argument("--layers", type=int, default=32)
    p.add_argument("--kv-heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32", "fp8"])
    p.add_argument("--cufile", action="store_true", help="use CuFileBackend (GPU-Direct-Storage)")
    p.add_argument("--pages-per-request", type=int, default=64)
    p.add_argument("--request-prefix", default="req")
    p.add_argument("--checkpoint-every", type=int, default=16,
                   help="save manifest every N requests (crash recovery)")
    args = p.parse_args(argv)

    layout = PageLayout(args.layers, args.kv_heads, args.head_dim, args.dtype)
    page_bytes = layout.page_bytes
    total_bytes = int(args.size_gib * GIB)
    num_pages = max(1, total_bytes // page_bytes)
    pages_per_req = max(1, args.pages_per_request)
    num_requests = (num_pages + pages_per_req - 1) // pages_per_req
    actual_bytes = num_pages * page_bytes

    if args.cufile:
        if not has_cufile():
            raise SystemExit("--cufile requested but libcufile.so not available; "
                             "install GPUDirect Storage (nvidia-fs) on a Linux+GPU host.")
        backend = CuFileBackend()
        gpu = True
    else:
        backend = HostBackend()
        gpu = False

    print(f"backend={type(backend).__name__} gpu={gpu}")
    print(f"layout: layers={layout.num_layers} kv_heads={layout.num_kv_heads} "
          f"head_dim={layout.head_dim} dtype={layout.dtype}")
    print(f"page_bytes={page_bytes} ({page_bytes / 1024:.0f} KiB)  PAGE_TOKENS={PAGE_TOKENS}")
    print(f"target={args.size_gib} GiB -> num_pages={num_pages} "
          f"actual={actual_bytes / GIB:.2f} GiB")
    print(f"requests={num_requests} pages/req={pages_per_req}")
    print(f"pool={args.pool}  manifest={args.manifest}")

    manifest = Manifest.load(args.manifest)
    pool = PagedPool.open(backend, args.pool, page_bytes, manifest.live_pages())

    from bench._buf import AlignedBuf
    buf = AlignedBuf(page_bytes, gpu=gpu)
    try:
        buf._reg = backend.register_buf(buf.ptr, page_bytes)
    except Exception as e:
        print(f"(warn) register_buf failed: {e}")
        buf._reg = None

    try:
        t0 = time.perf_counter()
        page_idx = 0
        written_pages = 0
        for r in range(num_requests):
            n = min(pages_per_req, num_pages - page_idx)
            page_ids = pool.allocate(n)
            for pid in page_ids:
                buf.fill_page(pid)
                pool.write_region(pid, 0, buf.ptr, page_bytes)
                written_pages += 1
            meta = RequestMeta(layout.num_layers, layout.num_kv_heads,
                               layout.head_dim, layout.dtype, n * PAGE_TOKENS)
            manifest.put(f"{args.request_prefix}_{r:06d}", page_ids, meta)
            page_idx += n
            if (r + 1) % args.checkpoint_every == 0:
                manifest.save_atomic()
        manifest.save_atomic()
        t1 = time.perf_counter()
        dt = t1 - t0
        bw = (written_pages * page_bytes) / dt / GIB if dt > 0 else 0.0
        print("-" * 60)
        print(f"WROTE {written_pages * page_bytes / GIB:.2f} GiB "
              f"({written_pages} pages) in {dt:.2f}s -> {bw:.2f} GiB/s")
        print(f"pool file size: {pool.num_pages * page_bytes / GIB:.2f} GiB "
              f"({pool.num_pages} pages)")
    finally:
        if buf._reg is not None:
            try:
                backend.deregister_buf(buf._reg)
            except Exception:
                pass
        pool.close()


if __name__ == "__main__":
    main()
