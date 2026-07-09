"""gds-kvcache CLI: subcommand dispatcher.

Subcommands:
  smoke   Small host-path round-trip smoke test (laptop-safe, no GPU).
  write   Write ~N GiB of paged KV cache to a local NVMe pool. (bench/write_kv)
  read    Batch-read the pool and report read bandwidth + latency. (bench/read_kv)

`write` and `read` forward their remaining argv to bench.write_kv / bench.read_kv,
which define their own argparse. Run `gds-kvcache <cmd> --help` for flags.

The console script is registered as `gds-kvcache` (see pyproject.toml); the
module also runs as `python -m gds_kvcache.cli <cmd> ...`.
"""
from __future__ import annotations

import argparse
import sys

USAGE = """\
gds-kvcache — paged KV cache offload to local NVMe via GPUDirect Storage.

usage:
  gds-kvcache smoke  [SMOKE FLAGS]        # tiny host round-trip (laptop-safe)
  gds-kvcache write  [WRITE FLAGS]        # write ~N GiB to a pool
  gds-kvcache read   [READ FLAGS]         # batch-read + bandwidth

Examples:
  gds-kvcache smoke
  gds-kvcache write --size-gib 200 --cufile --pool /mnt/nvme/kv/pool.bin
  gds-kvcache read  --cufile --verify --pool /mnt/nvme/kv/pool.bin
"""


def _smoke_main(argv):
    """Small host-path write+read+verify round-trip. No GPU, no large files."""
    p = argparse.ArgumentParser(prog="gds-kvcache smoke", description=_smoke_main.__doc__)
    p.add_argument("--pool", default="pool.bin")
    p.add_argument("--manifest", default="manifest.json")
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--kv-heads", type=int, default=4)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32", "fp8"])
    p.add_argument("--requests", type=int, default=8)
    p.add_argument("--pages-per-request", type=int, default=4)
    args = p.parse_args(argv)

    import time

    import numpy as np

    from gds_kvcache.host_backend import HostBackend
    from gds_kvcache.page import PAGE_TOKENS, PageLayout
    from gds_kvcache.store import KVStore

    layout = PageLayout(args.layers, args.kv_heads, args.head_dim, args.dtype)
    np_dtype = {"fp16": np.float16, "fp32": np.float32,
                "bf16": np.float16, "fp8": np.uint8}[args.dtype]
    store = KVStore(args.pool, args.manifest, layout, backend=HostBackend())
    num_tokens = PAGE_TOKENS * args.pages_per_request
    src_all = {}
    try:
        t0 = time.perf_counter()
        total = 0
        for r in range(args.requests):
            kvs = []
            for _ in range(layout.num_layers):
                k = np.arange(num_tokens * layout.num_kv_heads * layout.head_dim,
                              dtype=np_dtype).reshape(num_tokens, layout.num_kv_heads, layout.head_dim)
                kvs.append((k, k + 1))
            src_all[r] = kvs
            store.put(f"r{r}", [(k.ctypes.data, v.ctypes.data) for (k, v) in kvs], num_tokens)
            total += layout.page_bytes * args.pages_per_request
        t1 = time.perf_counter()
        write_bw = total / (t1 - t0) / 1e9

        t0 = time.perf_counter()
        for r in range(args.requests):
            dst = [(np.zeros((num_tokens, layout.num_kv_heads, layout.head_dim), dtype=np_dtype),
                    np.zeros_like(np.zeros((num_tokens, layout.num_kv_heads, layout.head_dim), dtype=np_dtype)))
                   for _ in range(layout.num_layers)]
            store.get(f"r{r}", [(k.ctypes.data, v.ctypes.data) for (k, v) in dst])
            for (sk, sv), (dk, dv) in zip(src_all[r], dst):
                assert np.array_equal(sk, dk), f"K mismatch in r{r}"
                assert np.array_equal(sv, dv), f"V mismatch in r{r}"
        t1 = time.perf_counter()
        read_bw = total / (t1 - t0) / 1e9

        print(f"smoke: requests={args.requests} pages/req={args.pages_per_request} "
              f"page_bytes={layout.page_bytes} total={total / 1e6:.1f}MB")
        print(f"backend=HostBackend")
        print(f"write BW = {write_bw:.2f} GB/s")
        print(f"read  BW = {read_bw:.2f} GB/s")
        print("VERIFY: OK")
    finally:
        store.close()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE)
        return
    cmd, rest = argv[0], argv[1:]
    if cmd == "smoke":
        _smoke_main(rest)
    elif cmd == "write":
        from bench.write_kv import main as write_main
        write_main(rest)
    elif cmd == "read":
        from bench.read_kv import main as read_main
        read_main(rest)
    else:
        raise SystemExit(f"unknown subcommand {cmd!r}; use `smoke`, `write`, or `read`.")


if __name__ == "__main__":
    main()
