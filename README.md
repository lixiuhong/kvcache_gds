# gds-kvcache

Paged, layer-first KV cache offload to local NVMe via GPUDirect Storage (cuFile),
with a host fallback so it develops and tests on macOS without a GPU. No Mooncake,
no RDMA, no network.

## Layout

- Page = 64 tokens. Inside a page, layer-first: `L0_K, L0_V, L1_K, L1_V, ...`.
- Single pool file `pool.bin` = sequence of pages; `page_id == page index`.
- Manifest `manifest.json` maps `request_id -> [page_id, ...]`, saved atomically.

## Quickstart

```bash
pip install -e ".[test]"
pytest -q
python -m gds_kvcache.cli --requests 8 --pages-per-request 4
```

## Usage

```python
from gds_kvcache import KVStore, PageLayout, HostBackend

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

## Status (v1)

- num_tokens must be a multiple of 64.
- Synchronous per-layer-tile I/O; async batch dispatch is a future task.
- Engine adapters (vLLM/SGLang) are out of scope for v1.
