# GDS KV Cache Storage — Design Spec

- **Date:** 2026-07-07
- **Status:** Approved (design), pending implementation plan
- **Owner:** lixiuhong
- **Target runtime:** Linux + NVIDIA GPU + CUDA + `nvidia-fs` (GPUDirect Storage) driver, local NVMe disk
- **Dev host:** macOS (no GPU) — develop via the GPU-less fallback backend; validate cuFile path on the Linux+GPU box

## 1. Goal

A from-scratch, dependency-light library that stores LLM KV cache on local NVMe and reads it back into GPU memory (or host pinned memory) using GPUDirect Storage (cuFile), with **no dependence on Mooncake or similar KV-transfer frameworks**.

Scope of v1:

- Offload (write) KV cache from GPU → NVMe, and load (read) NVMe → GPU/host.
- Single local NVMe pool file, paged, layer-first within each page.
- Engine-agnostic core; vLLM/SGLang adapters are explicitly out of scope for v1.
- Single-process owner (no multi-host / RDMA / network).

## 2. Non-goals (YAGNI for v1)

- No multi-host, RDMA, or network transfer (Mooncake-style).
- No cross-process pool sharing.
- No fp8 quantization path (only a dtype hook).
- No engine adapter implementation (core only; adapters come later).
- No concurrent-writer support across processes (single owner).

## 3. Storage layout

### 3.1 Page = 64 tokens, layer-first inside

- **Page** is the physical unit in the pool file and the allocation/free granularity.
- 64 tokens per page (fixed `PAGE_TOKENS = 64`).
- **Inside a page, layout is layer-first:** for the 64 tokens, bytes are ordered
  `L0_K, L0_V, L1_K, L1_V, …, L_{n-1}_K, L_{n-1}_V`.
- Each `Lx_K` / `Lx_V` is a C-contiguous tensor of shape `[64, num_kv_heads, head_dim]` in the configured `dtype`.
- Therefore a page's byte size is:
  `page_bytes = 64 * num_layers * 2 * num_kv_heads * head_dim * dtype_bytes`.
- The page is padded to a 4096-byte boundary (cuFile alignment requirement). In typical configs (e.g. 32 layers, 8 KV heads, head_dim 128, fp16) the unpadded size is already 8 MiB and 4 KiB-aligned; padding only matters for small configs.

### 3.2 Pool file

- A single file `pool.bin` is a sequence of pages.
- **Append-only writes:** new pages are appended at the tail (current file end).
- **Free list:** evicting a request marks its pages free (offset + length added to a free list). Future allocations prefer best-fit free pages before extending the file.
- **Compaction:** a background pass rewrites live pages contiguously, rewrites the manifest page-ids, and truncates the file. Triggered by a fragmentation threshold (e.g. freed bytes > 50% of file size) or manually.
- Opened with `O_DIRECT | O_RDWR` for the cuFile path.

### 3.3 Manifest

- Maps `request_id → [page_id, …]` (ordered list of pages backing that request's tokens, left-to-right = token order).
- Also records per-request metadata: `num_layers, num_kv_heads, head_dim, dtype, num_tokens`.
- `page_id` is the page's integer index into the pool file: `file_offset = page_id * page_bytes`, `length = page_bytes`. No separate persisted page table — the mapping is implicit.
- Persisted atomically: write to `manifest.json.tmp`, `fsync`, `os.replace`. A crash must never leave the manifest inconsistent with pool state.
- On open: `num_pages = file_size // page_bytes`; free pages = all page_ids in `[0, num_pages)` not referenced by any request. Reconcile against actual file size; truncate any partial tail page left by a crash mid-append.

## 4. Components

```
gds_kvcache/
├── cufile_backend.py   # ctypes → libcufile.so: Read/Write/BufRegister/Deregister
├── host_backend.py     # GPU-less fallback: os.pread/pwrite into pinned/mmap buffer
├── pool.py             # PagedPool: append/free pages, free-list, compaction
├── manifest.py         # Manifest: request_id → [page_id], atomic persist
├── page.py             # PageLayout: layer-first encode/decode, dtype/shape math
├── store.py            # KVStore: public put/get/evict; wires pool+manifest+backend
├── io.py               # async/batched read/write dispatcher (one batch per stream)
└── cli.py              # smoke test + bench: write N pages, read back, verify
```

Each module has one responsibility and is independently testable. `store.py` is the only public surface; everything behind it is replaceable.

### 4.1 `page.py` — `PageLayout`

Holds the immutable shape config (`num_layers, num_kv_heads, head_dim, dtype`) and exposes:

- `page_bytes` — total padded page size.
- `layer_bytes` — bytes for one K or V tensor in a page = `64 * num_kv_heads * head_dim * dtype_bytes`.
- `layer_offset(layer, which)` — byte offset of K or V within the page, for sub-page reads.
- `page_offset_in_request(token_idx)` — which page a token falls in (`token_idx // 64`).

### 4.2 `Backend` protocol

```python
class Backend(Protocol):
    def open(self, path: str) -> Handle: ...
    def read(self, h: Handle, file_offset: int, dst_ptr: int, size: int) -> None: ...
    def write(self, h: Handle, file_offset: int, src_ptr: int, size: int) -> None: ...
    def register_buf(self, ptr: int, size: int) -> BufHandle: ...
    def deregister_buf(self, b: BufHandle) -> None: ...
    def close(self, h: Handle) -> None: ...
```

- `CuFileBackend`: `open` = `open(O_DIRECT)` + `cuFileHandleRegister`; `read`/`write` call `cuFileRead`/`cuFileWrite` with a registered GPU pointer; offsets/sizes/pointers must be 4 KiB-aligned (pad at page boundaries — pages are already aligned, so sub-page layer reads may need aligned sub-page windows).
- `HostBackend`: identical surface; `read`/`write` use `os.pread`/`os.pwrite` into a `cudaHostAlloc`-pinned buffer (or `mmap` buffer) when CUDA is available, or a plain `bytearray` when not (Mac dev). Enables developing pool/manifest/compaction with no GPU.

`store.py` picks the backend at init: `CuFileBackend` if `libcufile.so` loads and a CUDA context is active, else `HostBackend`.

### 4.3 `pool.py` — `PagedPool`

- `allocate(n_pages) -> list[page_id]` — best-fit from free list, else extend file.
- `free(page_ids)` — return pages to free list.
- `page_file_offset(page_id) -> int`.
- `compact()` — rewrite live pages contiguously, remap page table, truncate.
- Owns the open file handle / cuFile handle (delegated to the backend).

### 4.4 `manifest.py` — `Manifest`

- `put(request_id, page_ids, meta)`, `get(request_id) -> (page_ids, meta)`, `evict(request_id)`.
- `save_atomic()`, `load()`.
- Free-list reconstruction on load: every page index in `[0, num_pages)` not referenced by any request is free.

### 4.5 `store.py` — `KVStore` (public API)

```python
class KVStore:
    def __init__(self, pool_path, manifest_path, layout: PageLayout, backend: Backend | None = None): ...
    def put(self, request_id: str, kv_ptrs: list[tuple[int, int]], num_tokens: int) -> None: ...
        # kv_ptrs: per-layer (k_gpu_ptr, v_gpu_ptr); len == layout.num_layers
        # allocates ceil(num_tokens/64) pages, writes each page from the layer tensors
    def get(self, request_id: str, dst_kv_ptrs: list[tuple[int, int]],
            layers: range | None = None) -> None: ...
        # reads pages into caller-provided GPU pointers; layers=None means all
    def evict(self, request_id: str) -> None: ...
    def flush(self) -> None: ...   # atomic manifest save + fsync
```

Pointers are raw integer device/host pointers (so the caller can pass `vLLM`/`SGLang` tensor `.data_ptr()` or a `cupy`/`torch` allocation). The store does not own the GPU buffers — the caller does.

### 4.6 `io.py` — batched/async dispatcher

- v1 can ship a synchronous loop (correctness first).
- Upgrade path: `cuFileReadAsync` / batch submit per `cudaStream_t`, sync on the stream.
- Same `Backend` protocol, so the async dispatcher is an `io.py` upgrade, not a rewrite.

## 5. Data flow

### 5.1 Write (offload GPU → NVMe)

1. Caller calls `put(request_id, kv_ptrs, num_tokens)`.
2. Store allocates `ceil(num_tokens / 64)` pages (reuses existing partial pages if the request was written before and grew — v1: treat each `put` as full replace for that request).
3. Register the GPU source buffer at page granularity (one `register_buf` per page-sized region; reuse registrations across calls when possible).
4. For each page: assemble layer-first bytes **in-place from the caller's per-layer GPU tensors** — but since the caller's tensors are per-layer and the page is layer-first, the write issues one `backend.write` per layer-tile into the page's `(layer, k|v)` offset, OR copies layer tiles into a staging page buffer and writes once. **Decision: write per layer-tile** (one cuFileWrite per (page, layer, k|v)) to avoid a staging copy; cuFile handles non-contiguous sub-page writes as long as offset/size/ptr are 4 KiB-aligned, so layer tiles are padded to alignment at the page boundary.
5. Atomic manifest update: `request_id → [page_ids]` + meta.

### 5.2 Read (load NVMe → GPU)

1. Caller calls `get(request_id, dst_kv_ptrs, layers=...)`.
2. Manifest lookup → `page_ids` + layout.
3. For each page, for each requested layer (or all layers): `backend.read(handle, page_file_offset + layer_offset, dst_kv_ptrs[layer].k_ptr + page_local_token_offset, layer_bytes)`.
   - When `layers is None` and the whole page is wanted, read the entire page in one `backend.read` into a page-sized staging GPU buffer, then scatter into per-layer destination tensors — OR read per-layer directly. **Decision: default to whole-page read into a contiguous page-sized GPU buffer when the caller provides one; otherwise per-layer reads.** This keeps the hot path one cuFileRead per page.
4. Sync (sync backend for v1; stream-sync for async).

### 5.3 Evict

- `evict(request_id)` → free its pages, remove from manifest, atomic save.
- Compaction runs when fragmentation threshold exceeded.

## 6. Error handling

- cuFile errors raise `GDSIOError` carrying the `CUFILE_STATUS` code. Reads never return partial data silently — on short read, retry the remainder; on hard error, raise.
- Manifest writes are atomic (`.tmp` + `os.replace`); a crash leaves the last consistent manifest.
- On open, the pool reconciles manifest vs file size (`num_pages = file_size // page_bytes`); if the file is larger than live pages (crash mid-append), the tail is reclaimed as free.
- Free-list is derivable from the manifest + file size, so recovery needs no extra journal.

## 7. Testing

- **Unit tests, run on Mac via `HostBackend` (no GPU):**
  - `page.py`: layer offset / byte math for fp16 and bf16; 4096 padding.
  - `pool.py`: append → free → best-fit reuse → compaction truncates; free-list rebuild on reopen.
  - `manifest.py`: put/get/evict; crash-recovery (kill mid-write, reopen, verify last-good state); free-list reconciliation.
  - `store.py` round-trip: write a request, read it back, compare with `numpy.array_equal` (host) — the canonical gate.
- **Linux+GPU tests, same suite parameterized over `CuFileBackend`:**
  - Round-trip with `torch.allclose` on GPU tensors.
  - CLI bench: write/read N pages, report bandwidth; verify via `nvidia-smi` that GPU pointers are populated (no host bounce).
- The `page_roundtrip` test is the merge gate.

## 8. Open questions / decisions deferred to implementation plan

- **Compaction:** since `page_id == file index`, compaction renumbers live pages to a dense `[0, N)` range and rewrites the manifest atomically (`.tmp` + `os.replace`). Free-list is recomputed from the new manifest. No stable page-id guarantee — callers hold `request_id`, not page-ids, so this is internal.
- **Buffer registration caching:** register per page-sized region and cache, vs register/deregister per call. Lean toward a small LRU of registrations.
- **Sub-page layer read alignment:** confirm minimum aligned sub-page window cuFile accepts; may need to round layer reads up to 4 KiB and over-read into a scratch GPU buffer. Resolve during implementation against the real `nvidia-fs` version on the target box.

## 9. Out of scope, explicitly

vLLM / SGLang / TensorRT-LLM adapters, multi-host transfer, RDMA, fp8, cross-process sharing, concurrent multi-writer safety.
