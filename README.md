# gds-kvcache

Paged, layer-first KV cache offload to local NVMe via GPUDirect Storage (cuFile),
with a host fallback so it develops and tests on macOS without a GPU. No Mooncake,
no RDMA, no network.

## Layout

- Page = 64 tokens. Inside a page, layer-first: `L0_K, L0_V, L1_K, L1_V, ...`.
- Single pool file `pool.bin` = sequence of pages; `page_id == page index`.
- Manifest `manifest.json` maps `request_id -> [page_id, ...]`, saved atomically.

## Install

```bash
pip install -e ".[test]"      # core + tests (numpy)
pip install -e ".[gpu]"       # add torch (only needed for --cufile bench buffers)
```

`--cufile` additionally requires **Linux + NVIDIA GPU + the `nvidia-fs` driver**
(GPUDirect Storage). On macOS / no-GPU hosts, use the default host path.

## CLI

Three subcommands (`gds-kvcache` console script, or `python -m gds_kvcache.cli`):

| Subcommand | Purpose |
|------------|---------|
| `smoke` | Tiny host-path write+read+verify round-trip (laptop-safe, no GPU). |
| `write` | Write ~N GiB of paged KV cache to a local NVMe pool. |
| `read`  | Batch-read the pool; report read bandwidth + per-page latency. |

`write` / `read` forward their flags to `bench.write_kv` / `bench.read_kv`.
Run `gds-kvcache <cmd> --help` for the full flag list.

## Step-by-step: run the 200 GiB read-bandwidth test on a server

All commands assume the pool + manifest live on the local NVMe device you want
to benchmark, e.g. `/mnt/nvme/kv/`. Run from the repo root.

### Step 0 — install + unit tests (any host)

```bash
pip install -e ".[test,gpu]"
pytest -q
```

### Step 1 — laptop-safe smoke test (host path, ~8 MB, no GPU)

Confirms the library + CLI are healthy before touching the big NVMe device.

```bash
gds-kvcache smoke
# expected: ends with "VERIFY: OK"
```

### Step 2 — tiny cuFile sanity check on the server (~1 GiB, GPU-Direct)

Before writing 200 GiB, verify the cuFile path works on this box: a small write
+ read + verify. If this errors (e.g. `cuFileHandleRegister failed`), the
`CUfileDescr_t` struct in `gds_kvcache/cufile_backend.py` may need adjusting to
your `nvidia-fs` version — paste the error code and we'll fix it.

```bash
POOL=/mnt/nvme/kv/pool.bin
MAN=/mnt/nvme/kv/manifest.json

gds-kvcache write --pool $POOL --manifest $MAN \
    --size-gib 1 --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16 --cufile

gds-kvcache read --pool $POOL --manifest $MAN \
    --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16 --cufile --verify
# expected: "VERIFY: OK" + a read BW number
```

### Step 3 — write ~200 GiB of KV cache to NVMe (GPU-Direct-Storage)

Default config: 32 layers / 8 KV heads / head_dim 128 / fp16 → page = 8 MiB,
~25600 pages total. Manifest checkpoints every 16 requests so a crash mid-write
keeps the last consistent state.

```bash
gds-kvcache write --pool $POOL --manifest $MAN \
    --size-gib 200 --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16 --cufile
# prints: "WROTE 200.00 GiB (25600 pages) in <s> -> <GiB/s> write BW"
```

### Step 4 — batch read + bandwidth (full sequential read)

```bash
gds-kvcache read --pool $POOL --manifest $MAN \
    --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16 --cufile --verify --repeat 3
# prints per-repeat read BW + latency (min/med/p99/max), then mean/min/max over repeats
```

### Step 5 — random-read sample (optional, tests non-sequential bandwidth)

```bash
gds-kvcache read --pool $POOL --manifest $MAN \
    --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16 \
    --cufile --shuffle --max-gib 10 --repeat 3
```

### Cleanup

```bash
rm -f $POOL $MAN $MAN.tmp
```

## Programmatic usage

```python
from gds_kvcache import KVStore, PageLayout, HostBackend  # or CuFileBackend

layout = PageLayout(num_layers=32, num_kv_heads=8, head_dim=128, dtype="fp16")
store = KVStore("pool.bin", "manifest.json", layout, backend=HostBackend())
# kv_ptrs: list of (k_data_ptr, v_data_ptr) per layer (torch tensor .data_ptr())
store.put("req_0", kv_ptrs, num_tokens=256)
store.get("req_0", dst_kv_ptrs)
store.evict("req_0")
store.close()
```

On Linux+GPU with the `nvidia-fs` driver, pass `backend=CuFileBackend()` for
GPU-Direct-Storage DMA straight into VRAM.

## Notes / v1 limits

- `num_tokens` must be a multiple of 64 (PAGE_TOKENS).
- The `write`/`read` bench uses whole-page I/O (one cuFileRead/Write per page);
  the programmatic `KVStore` uses per-layer-tile I/O (engine path). Async batch
  dispatch (`cuFileReadAsync`) is a future task.
- Engine adapters (vLLM/SGLang) are out of scope for v1.
