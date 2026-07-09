"""CLI: write N fake KV pages, read them back, verify, report bandwidth.

Uses HostBackend by default; set --cufile to require CuFileBackend (Linux+GPU).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from gds_kvcache.cufile_backend import CuFileBackend, has_cufile
from gds_kvcache.host_backend import HostBackend
from gds_kvcache.page import PAGE_TOKENS, PageLayout
from gds_kvcache.store import KVStore


def main(argv=None):
    p = argparse.ArgumentParser(description="GDS KV cache smoke test + bench")
    p.add_argument("--pool", default="pool.bin")
    p.add_argument("--manifest", default="manifest.json")
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--kv-heads", type=int, default=4)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32", "fp8"])
    p.add_argument("--requests", type=int, default=8)
    p.add_argument("--pages-per-request", type=int, default=4)
    p.add_argument("--cufile", action="store_true", help="require CuFileBackend")
    args = p.parse_args(argv)

    layout = PageLayout(args.layers, args.kv_heads, args.head_dim, args.dtype)
    np_dtype = {"fp16": np.float16, "fp32": np.float32, "bf16": np.float16, "fp8": np.uint8}[args.dtype]

    if args.cufile:
        if not has_cufile():
            raise SystemExit("--cufile requested but libcufile.so not available")
        backend = CuFileBackend()
    else:
        backend = HostBackend()

    store = KVStore(args.pool, args.manifest, layout, backend=backend)
    num_tokens = PAGE_TOKENS * args.pages_per_request

    src_all = {}
    try:
        # Write
        t0 = time.perf_counter()
        total_bytes = 0
        for r in range(args.requests):
            kvs = []
            for _ in range(layout.num_layers):
                k = np.arange(num_tokens * layout.num_kv_heads * layout.head_dim,
                              dtype=np_dtype).reshape(num_tokens, layout.num_kv_heads, layout.head_dim)
                v = k + 1
                kvs.append((k, v))
            src_all[r] = kvs
            store.put(f"r{r}", [(k.ctypes.data, v.ctypes.data) for (k, v) in kvs], num_tokens)
            total_bytes += layout.page_bytes * args.pages_per_request
        t1 = time.perf_counter()
        write_bw = total_bytes / (t1 - t0) / 1e9

        # Read back + verify
        t0 = time.perf_counter()
        for r in range(args.requests):
            dst = []
            for _ in range(layout.num_layers):
                k = np.zeros((num_tokens, layout.num_kv_heads, layout.head_dim), dtype=np_dtype)
                v = np.zeros_like(k)
                dst.append((k, v))
            store.get(f"r{r}", [(k.ctypes.data, v.ctypes.data) for (k, v) in dst])
            for (sk, sv), (dk, dv) in zip(src_all[r], dst):
                assert np.array_equal(sk, dk), f"K mismatch in r{r}"
                assert np.array_equal(sv, dv), f"V mismatch in r{r}"
        t1 = time.perf_counter()
        read_bw = total_bytes / (t1 - t0) / 1e9

        print(f"requests={args.requests} pages/req={args.pages_per_request} "
              f"page_bytes={layout.page_bytes} total={total_bytes/1e6:.1f}MB")
        print(f"backend={type(backend).__name__}")
        print(f"write BW = {write_bw:.2f} GB/s")
        print(f"read  BW = {read_bw:.2f} GB/s")
        print("VERIFY: OK")
    finally:
        store.close()


if __name__ == "__main__":
    main()
