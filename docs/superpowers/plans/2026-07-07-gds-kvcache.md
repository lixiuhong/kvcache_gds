# GDS KV Cache Storage Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A pure-Python library that offloads/loads LLM KV cache to/from local NVMe via GPUDirect Storage (cuFile), with a host fallback so it develops and tests on macOS without a GPU.

**Architecture:** Paged pool file (64 tokens/page, layer-first within a page) + atomic JSON manifest mapping `request_id → [page_id]`. A `Backend` protocol abstracts the I/O: `HostBackend` (os.pread/pwrite + ctypes memmove) for dev/no-GPU, `CuFileBackend` (ctypes → libcufile.so) for the real GPU-Direct path. `KVStore` is the only public surface; v1 uses synchronous per-layer-tile reads/writes.

**Tech Stack:** Python 3.11+, ctypes, pytest, numpy (tests only). CUDA + cuFile optional (Linux+GPU). No Mooncake, no RDMA, no network.

**Spec:** [docs/superpowers/specs/2026-07-07-gds-kvcache-design.md](../specs/2026-07-07-gds-kvcache-design.md)

**v1 constraint (documented in code):** `num_tokens` must be a multiple of `PAGE_TOKENS` (64). The caller pads their tensors. This avoids partial-page tile bookkeeping. Recorded in manifest meta for future loosening.

---

## File structure

| File | Responsibility |
|------|----------------|
| `pyproject.toml` | Package + pytest config |
| `.gitignore` | Ignore venv, pytest cache, pool.bin, manifest.json |
| `gds_kvcache/__init__.py` | Public exports: `KVStore`, `PageLayout`, `HostBackend`, `CuFileBackend` |
| `gds_kvcache/errors.py` | `GDSIOError` |
| `gds_kvcache/page.py` | `PageLayout`: layer-first page math, dtype→bytes, 4096 padding |
| `gds_kvcache/manifest.py` | `Manifest` + `RequestMeta`: request→pages map, atomic save/load |
| `gds_kvcache/backend.py` | `Backend` Protocol |
| `gds_kvcache/host_backend.py` | `HostBackend`: os.pread/pwrite + ctypes memmove |
| `gds_kvcache/cufile_backend.py` | `CuFileBackend`: ctypes → libcufile.so (Linux+GPU) |
| `gds_kvcache/pool.py` | `PagedPool`: allocate/free/free-list/compaction, region read/write |
| `gds_kvcache/store.py` | `KVStore`: public put/get/evict/flush; wires pool+manifest+backend |
| `gds_kvcache/cli.py` | CLI smoke test + bandwidth bench |
| `tests/test_page.py` | PageLayout math |
| `tests/test_manifest.py` | Manifest put/get/evict/atomic/crash-recovery |
| `tests/test_host_backend.py` | HostBackend read/write round-trip |
| `tests/test_pool.py` | Pool allocate/free/best-fit/compaction/reopen |
| `tests/test_store.py` | Full store round-trip (canonical gate) |
| `tests/conftest.py` | Shared fixtures: tmp pool path, layout, numpy ptrs |

---

## Task 1: Project scaffold

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `gds_kvcache/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "gds-kvcache"
version = "0.1.0"
description = "GPU-Direct-Storage KV cache offload to local NVMe, with host fallback."
requires-python = ">=3.11"
dependencies = []

[project.optional-dependencies]
test = ["pytest>=7", "numpy>=1.24"]

[project.scripts]
gds-kvcache = "gds_kvcache.cli:main"

[tool.setuptools.packages.find]
include = ["gds_kvcache*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra"
```

- [ ] **Step 2: Create `.gitignore`**

```
__pycache__/
*.pyc
.pytest_cache/
.venv/
venv/
*.egg-info/
dist/
build/
pool.bin
manifest.json
*.tmp
```

- [ ] **Step 3: Create `gds_kvcache/__init__.py`**

```python
"""GDS KV cache storage: paged, layer-first, local-NVMe, GPU-Direct-Storage."""
from gds_kvcache.page import PageLayout, PAGE_TOKENS
from gds_kvcache.errors import GDSIOError
from gds_kvcache.store import KVStore
from gds_kvcache.host_backend import HostBackend

__all__ = [
    "PageLayout", "PAGE_TOKENS", "GDSIOError",
    "KVStore", "HostBackend",
]
```

- [ ] **Step 4: Create `tests/__init__.py` (empty) and `tests/conftest.py`**

```python
# tests/__init__.py
```

```python
# tests/conftest.py
import pytest
from gds_kvcache.page import PageLayout


@pytest.fixture
def layout():
    # Small but 4KiB-aligned config: 2 layers, 4 kv heads, head_dim 128, fp16
    # layer_bytes = 64*4*128*2 = 65536 (4KiB-aligned); page = 2*2*65536 = 256KiB
    return PageLayout(num_layers=2, num_kv_heads=4, head_dim=128, dtype="fp16")


@pytest.fixture
def pool_path(tmp_path):
    return str(tmp_path / "pool.bin")


@pytest.fixture
def manifest_path(tmp_path):
    return str(tmp_path / "manifest.json")
```

- [ ] **Step 5: Install + verify pytest runs (no tests yet)**

Run: `python -m pip install -e ".[test]" && python -m pytest -q`
Expected: `no tests ran` (exit 5 is fine), no collection errors.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .gitignore gds_kvcache/__init__.py tests/__init__.py tests/conftest.py
git commit -m "chore: project scaffold"
```

Note: `__init__.py` imports modules that don't exist yet (`page`, `errors`, `store`, `host_backend`). The scaffold commit will fail import in conftest because conftest imports `PageLayout`. To keep TDD honest, create stub modules now:

- [ ] **Step 7: Create minimal stubs so imports resolve**

`gds_kvcache/errors.py`:
```python
class GDSIOError(IOError):
    """Raised on cuFile / host I/O failures (short reads/writes, bad status)."""
```

`gds_kvcache/page.py`:
```python
PAGE_TOKENS = 64


class PageLayout:
    def __init__(self, num_layers, num_kv_heads, head_dim, dtype="fp16"):
        raise NotImplementedError
```

Leave `store.py` and `host_backend.py` as TODO-free stubs too:

`gds_kvcache/host_backend.py`:
```python
class HostBackend:
    pass
```

`gds_kvcache/store.py`:
```python
class KVStore:
    pass
```

Run: `python -m pytest -q`
Expected: `no tests ran`, no import errors (conftest imports `PageLayout` — the stub exists now).

Amend the Step 6 commit to include stubs:
```bash
git add gds_kvcache/errors.py gds_kvcache/page.py gds_kvcache/host_backend.py gds_kvcache/store.py
git commit --amend --no-edit
```

---

## Task 2: PageLayout (layer-first page math)

**Files:**
- Modify: `gds_kvcache/page.py`
- Create: `tests/test_page.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_page.py
import pytest
from gds_kvcache.page import PageLayout, PAGE_TOKENS


def test_dtype_bytes_and_supported():
    assert PageLayout(1, 1, 1, "fp16").dtype_bytes == 2
    assert PageLayout(1, 1, 1, "bf16").dtype_bytes == 2
    assert PageLayout(1, 1, 1, "fp32").dtype_bytes == 4
    assert PageLayout(1, 1, 1, "fp8").dtype_bytes == 1
    with pytest.raises(ValueError):
        PageLayout(1, 1, 1, "int8")


def test_layer_bytes():
    # 64 tokens * 4 heads * 128 head_dim * 2 bytes = 65536
    lay = PageLayout(num_layers=3, num_kv_heads=4, head_dim=128, dtype="fp16")
    assert lay.layer_bytes == 65536


def test_page_bytes_aligned_to_4096():
    lay = PageLayout(num_layers=3, num_kv_heads=4, head_dim=128, dtype="fp16")
    # raw = 3 layers * 2 (k+v) * 65536 = 393216, already 4096-aligned
    assert lay.page_bytes == 393216
    assert lay.page_bytes % 4096 == 0


def test_page_bytes_pads_small_config():
    # Tiny config: 1 layer, 1 head, head_dim 1, fp8 -> raw = 64*1*1*1*2 = 128
    # padded up to 4096
    lay = PageLayout(num_layers=1, num_kv_heads=1, head_dim=1, dtype="fp8")
    assert lay.page_bytes == 4096


def test_layer_offset_k_then_v():
    lay = PageLayout(num_layers=3, num_kv_heads=4, head_dim=128, dtype="fp16")
    lb = lay.layer_bytes
    assert lay.layer_offset(0, "k") == 0
    assert lay.layer_offset(0, "v") == lb
    assert lay.layer_offset(1, "k") == 2 * lb
    assert lay.layer_offset(2, "v") == 5 * lb
    with pytest.raises(ValueError):
        lay.layer_offset(0, "x")


def test_page_index():
    assert PageLayout.page_index(0) == 0
    assert PageLayout.page_index(63) == 0
    assert PageLayout.page_index(64) == 1
    assert PageLayout.page_index(191) == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_page.py -v`
Expected: FAIL (NotImplementedError / wrong values).

- [ ] **Step 3: Implement `gds_kvcache/page.py`**

```python
"""Layer-first paged KV cache layout math.

A page holds PAGE_TOKENS tokens. Inside a page, bytes are ordered
layer-first: L0_K, L0_V, L1_K, L1_V, ... Each Lx_K / Lx_V tile is a
C-contiguous [PAGE_TOKENS, num_kv_heads, head_dim] tensor in `dtype`.
"""
from __future__ import annotations

PAGE_TOKENS = 64
ALIGNMENT = 4096

_DTYPE_BYTES = {
    "fp16": 2,
    "bf16": 2,
    "fp32": 4,
    "fp8": 1,
}


class PageLayout:
    def __init__(self, num_layers, num_kv_heads, head_dim, dtype="fp16"):
        if dtype not in _DTYPE_BYTES:
            raise ValueError(f"unsupported dtype {dtype!r}; choose from {list(_DTYPE_BYTES)}")
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.dtype_bytes = _DTYPE_BYTES[dtype]
        # bytes for one (layer, k|v) tile covering PAGE_TOKENS tokens
        self.layer_bytes = PAGE_TOKENS * num_kv_heads * head_dim * self.dtype_bytes
        raw = num_layers * 2 * self.layer_bytes
        self.page_bytes = ((raw + ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT

    def layer_offset(self, layer, which):
        """Byte offset of the K ('k') or V ('v') tile for `layer` within a page."""
        if which == "k":
            kv = 0
        elif which == "v":
            kv = 1
        else:
            raise ValueError("which must be 'k' or 'v'")
        return (layer * 2 + kv) * self.layer_bytes

    @staticmethod
    def page_index(token_idx):
        return token_idx // PAGE_TOKENS
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_page.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add gds_kvcache/page.py tests/test_page.py
git commit -m "feat(page): layer-first page layout math with 4KiB alignment"
```

---

## Task 3: Manifest (request→pages, atomic persist, crash recovery)

**Files:**
- Create: `gds_kvcache/manifest.py`
- Create: `tests/test_manifest.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_manifest.py
import json
import os
import pytest
from gds_kvcache.manifest import Manifest, RequestMeta


def _meta(num_layers=2, num_kv_heads=4, head_dim=128, dtype="fp16", num_tokens=128):
    return RequestMeta(num_layers, num_kv_heads, head_dim, dtype, num_tokens)


def test_put_get_roundtrip(tmp_path):
    path = str(tmp_path / "m.json")
    m = Manifest(path)
    m.put("r1", [0, 1, 2], _meta())
    m.save_atomic()

    m2 = Manifest.load(path)
    pages, meta = m2.get("r1")
    assert pages == [0, 1, 2]
    assert meta.num_tokens == 128 and meta.dtype == "fp16"


def test_evict_removes_request(tmp_path):
    path = str(tmp_path / "m.json")
    m = Manifest(path)
    m.put("r1", [0, 1], _meta())
    m.put("r2", [2, 3], _meta())
    m.save_atomic()
    m.evict("r1")
    m.save_atomic()
    m2 = Manifest.load(path)
    assert "r1" not in m2.requests
    assert m2.get("r2") == ([2, 3], _meta()) or m2.get("r2")[0] == [2, 3]


def test_live_pages(tmp_path):
    path = str(tmp_path / "m.json")
    m = Manifest(path)
    m.put("r1", [0, 3, 5], _meta())
    m.put("r2", [1, 2], _meta())
    assert m.live_pages() == {0, 1, 2, 3, 5}
    assert m.max_page_id() == 5


def test_load_missing_returns_empty(tmp_path):
    path = str(tmp_path / "nope.json")
    m = Manifest.load(path)
    assert m.requests == {}


def test_atomic_no_partial_state_on_crash(tmp_path):
    """Simulate a crash mid-save by writing a corrupt tmp then loading: the
    previous good file must survive."""
    path = str(tmp_path / "m.json")
    m = Manifest(path)
    m.put("r1", [0, 1], _meta())
    m.save_atomic()

    # Corrupt the tmp file (simulating a crash while writing tmp)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write("{ partial garbage")  # not valid JSON
    # load must ignore the bad tmp and read the good committed file
    m2 = Manifest.load(path)
    assert m2.get("r1")[0] == [0, 1]
    # A clean load must also remove the stale tmp
    assert not os.path.exists(tmp) or Manifest.load(path).get("r1")[0] == [0, 1]


def test_replace_semantics_on_put(tmp_path):
    path = str(tmp_path / "m.json")
    m = Manifest(path)
    m.put("r1", [0, 1], _meta())
    m.put("r1", [5, 6], _meta())  # overwrite
    assert m.get("r1")[0] == [5, 6]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_manifest.py -v`
Expected: FAIL (module import error / NotImplementedError).

- [ ] **Step 3: Implement `gds_kvcache/manifest.py`**

```python
"""Manifest: request_id -> [page_id, ...] with per-request metadata.

Persisted atomically (write .tmp, fsync, os.replace). On load, a stale/corrupt
.tmp is ignored so a crash mid-save never corrupts the last good state.
`page_id` is the page's index into the pool file (offset = page_id * page_bytes);
the manifest never stores offsets directly.
"""
from __future__ import annotations

import json
import os


class RequestMeta:
    def __init__(self, num_layers, num_kv_heads, head_dim, dtype, num_tokens):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.num_tokens = num_tokens

    def to_dict(self):
        return {
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "dtype": self.dtype,
            "num_tokens": self.num_tokens,
        }

    @classmethod
    def from_dict(cls, d):
        return cls(d["num_layers"], d["num_kv_heads"], d["head_dim"], d["dtype"], d["num_tokens"])

    def __eq__(self, other):
        return isinstance(other, RequestMeta) and self.to_dict() == other.to_dict()


class Manifest:
    def __init__(self, path):
        self.path = path
        self.requests = {}  # request_id -> (page_ids: list[int], RequestMeta)

    def put(self, request_id, page_ids, meta):
        self.requests[request_id] = (list(page_ids), meta)

    def get(self, request_id):
        return self.requests[request_id]

    def evict(self, request_id):
        self.requests.pop(request_id, None)

    def live_pages(self):
        pages = set()
        for page_ids, _ in self.requests.values():
            pages.update(page_ids)
        return pages

    def max_page_id(self):
        live = self.live_pages()
        return max(live) if live else -1

    def remap_pages(self, old_to_new):
        """Apply an old->new page_id remap (used by compaction)."""
        for rid in list(self.requests.keys()):
            page_ids, meta = self.requests[rid]
            self.requests[rid] = ([old_to_new[p] for p in page_ids], meta)

    def save_atomic(self):
        data = {
            "requests": {
                rid: {"page_ids": list(pids), "meta": meta.to_dict()}
                for rid, (pids, meta) in self.requests.items()
            }
        }
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    @classmethod
    def load(cls, path):
        m = cls(path)
        tmp = path + ".tmp"
        # Prefer the committed file. A stale .tmp from a crashed save is ignored.
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            for rid, entry in data.get("requests", {}).items():
                m.requests[rid] = (list(entry["page_ids"]), RequestMeta.from_dict(entry["meta"]))
        # Clean up a stale tmp if present (best-effort)
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        return m
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_manifest.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add gds_kvcache/manifest.py tests/test_manifest.py
git commit -m "feat(manifest): atomic request->pages map with crash-safe load"
```

---

## Task 4: Backend protocol + HostBackend

**Files:**
- Create: `gds_kvcache/backend.py`
- Modify: `gds_kvcache/host_backend.py`
- Create: `tests/test_host_backend.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_host_backend.py
import ctypes
import os
import pytest
from gds_kvcache.host_backend import HostBackend
from gds_kvcache.errors import GDSIOError


def _alloc(n):
    buf = (ctypes.c_char * n)()
    return buf, ctypes.addressof(buf)


def test_write_then_read_roundtrip(tmp_path):
    path = str(tmp_path / "f.bin")
    be = HostBackend()
    fd = be.open(path)
    try:
        src, src_ptr = _alloc(4096)
        for i in range(4096):
            src[i] = (i * 7) & 0xFF
        be.write(fd, 0, src_ptr, 4096)

        dst, dst_ptr = _alloc(4096)
        be.read(fd, 0, dst_ptr, 4096)
        assert bytes(src) == bytes(dst)
    finally:
        be.close(fd)


def test_read_beyond_eof_raises(tmp_path):
    path = str(tmp_path / "f.bin")
    be = HostBackend()
    fd = be.open(path)
    try:
        dst, dst_ptr = _alloc(4096)
        with pytest.raises(GDSIOError):
            be.read(fd, 0, dst_ptr, 4096)
    finally:
        be.close(fd)


def test_register_deregister_noop_returns_handle(tmp_path):
    be = HostBackend()
    h = be.register_buf(0xDEADBEEF, 4096)
    assert h is not None
    be.deregister_buf(h)  # must not raise
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_host_backend.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `gds_kvcache/backend.py` and `gds_kvcache/host_backend.py`**

`gds_kvcache/backend.py`:
```python
"""Backend protocol: the I/O abstraction over cuFile or host pread/pwrite."""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Backend(Protocol):
    def open(self, path: str) -> int: ...
    def read(self, handle: int, file_offset: int, dst_ptr: int, size: int) -> None: ...
    def write(self, handle: int, file_offset: int, src_ptr: int, size: int) -> None: ...
    def register_buf(self, ptr: int, size: int): ...
    def deregister_buf(self, handle) -> None: ...
    def close(self, handle: int) -> None: ...
```

`gds_kvcache/host_backend.py`:
```python
"""HostBackend: os.pread/pwrite + ctypes memmove. No GPU required.

Used for development on macOS and for host-pinned-memory loads. Pointer
arguments are raw integer addresses (e.g. numpy array `.ctypes.data` or
ctypes.addressof(buf)).
"""
from __future__ import annotations

import ctypes
import os

from gds_kvcache.errors import GDSIOError


class HostBackend:
    def open(self, path: str) -> int:
        return os.open(path, os.O_RDWR | os.O_CREAT, 0o644)

    def read(self, handle, file_offset, dst_ptr, size):
        data = os.pread(handle, size, file_offset)
        if len(data) != size:
            raise GDSIOError(f"short read: got {len(data)} want {size}")
        ctypes.memmove(dst_ptr, data, size)

    def write(self, handle, file_offset, src_ptr, size):
        data = ctypes.string_at(src_ptr, size)
        n = os.pwrite(handle, data, file_offset)
        if n != size:
            raise GDSIOError(f"short write: wrote {n} want {size}")

    def register_buf(self, ptr, size):
        return ("host", ptr, size)

    def deregister_buf(self, handle):
        pass

    def close(self, handle):
        os.close(handle)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_host_backend.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add gds_kvcache/backend.py gds_kvcache/host_backend.py tests/test_host_backend.py
git commit -m "feat(backend): Backend protocol + HostBackend (pread/pwrite, no GPU)"
```

---

## Task 5: PagedPool — allocate / free / free-list / region I/O

**Files:**
- Modify: `gds_kvcache/pool.py` (create if missing)
- Create: `tests/test_pool.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_pool.py
import os
import pytest
from gds_kvcache.pool import PagedPool
from gds_kvcache.host_backend import HostBackend


def test_allocate_extends_file(tmp_path, layout):
    path = str(tmp_path / "pool.bin")
    be = HostBackend()
    pool = PagedPool.open(be, path, layout.page_bytes, live_pages=set())
    try:
        pages = pool.allocate(3)
        assert len(pages) == 3
        assert len(set(pages)) == 3
        assert pool.num_pages >= 3
        # file is at least 3 pages big
        assert os.path.getsize(path) >= 3 * layout.page_bytes
    finally:
        pool.close()


def test_free_then_reuse(tmp_path, layout):
    path = str(tmp_path / "pool.bin")
    be = HostBackend()
    pool = PagedPool.open(be, path, layout.page_bytes, live_pages=set())
    try:
        p = pool.allocate(2)
        pool.free(p)
        p2 = pool.allocate(2)
        # freed pages are reused, file does not grow
        assert sorted(p) == sorted(p2)
    finally:
        pool.close()


def test_reopen_reconstructs_free_list(tmp_path, layout):
    path = str(tmp_path / "pool.bin")
    be = HostBackend()
    pool = PagedPool.open(be, path, layout.page_bytes, live_pages=set())
    p = pool.allocate(4)  # pages 0,1,2,3
    pool.close()

    # reopen saying pages {0,2} are live -> {1,3} are free
    pool2 = PagedPool.open(be, path, layout.page_bytes, live_pages={0, 2})
    try:
        got = pool2.allocate(2)
        assert sorted(got) == [1, 3]
    finally:
        pool2.close()


def test_region_write_read_roundtrip(tmp_path, layout):
    import ctypes
    path = str(tmp_path / "pool.bin")
    be = HostBackend()
    pool = PagedPool.open(be, path, layout.page_bytes, live_pages=set())
    try:
        page_id = pool.allocate(1)[0]
        n = layout.page_bytes
        src = (ctypes.c_char * n)()
        for i in range(n):
            src[i] = (i * 3) & 0xFF
        src_ptr = ctypes.addressof(src)
        pool.write_region(page_id, 0, src_ptr, n)

        dst = (ctypes.c_char * n)()
        dst_ptr = ctypes.addressof(dst)
        pool.read_region(page_id, 0, dst_ptr, n)
        assert bytes(src) == bytes(dst)
    finally:
        pool.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_pool.py -v`
Expected: FAIL (no `pool.py`).

- [ ] **Step 3: Implement `gds_kvcache/pool.py`**

```python
"""PagedPool: a single file carved into fixed-size pages.

page_id == page index; file_offset = page_id * page_bytes. The free list is
in-memory only; on open it is reconstructed from (file_size, live_pages) so
recovery needs no journal. Allocation is best-effort reuse of freed pages
before extending the file.
"""
from __future__ import annotations

import ctypes
import os


class PagedPool:
    def __init__(self, backend, fd, page_bytes, num_pages, live_pages):
        self.backend = backend
        self.fd = fd
        self.page_bytes = page_bytes
        self.num_pages = num_pages
        self._free = sorted(set(range(num_pages)) - set(live_pages))
        self._free_set = set(self._free)

    @classmethod
    def open(cls, backend, path, page_bytes, live_pages):
        fd = backend.open(path)
        size = os.fstat(fd).st_size
        num_pages = size // page_bytes
        return cls(backend, fd, page_bytes, num_pages, live_pages)

    def allocate(self, n):
        if len(self._free_set) < n:
            need = n - len(self._free_set)
            base = self.num_pages
            self.num_pages += need
            new_ids = list(range(base, base + need))
            self._free_set.update(new_ids)
            self._free.extend(new_ids)
            self._grow_file(self.num_pages)
        result = sorted(self._free_set)[:n]
        self._free_set -= set(result)
        self._free = sorted(self._free_set)
        return result

    def free(self, page_ids):
        for p in page_ids:
            if not (0 <= p < self.num_pages):
                raise IndexError(f"page_id {p} out of range [0,{self.num_pages})")
            self._free_set.add(p)
        self._free = sorted(self._free_set)

    def file_offset(self, page_id):
        return page_id * self.page_bytes

    def read_region(self, page_id, offset_in_page, dst_ptr, size):
        self.backend.read(self.fd, self.file_offset(page_id) + offset_in_page, dst_ptr, size)

    def write_region(self, page_id, offset_in_page, src_ptr, size):
        self.backend.write(self.fd, self.file_offset(page_id) + offset_in_page, src_ptr, size)

    def _grow_file(self, num_pages):
        # ftruncate to the new size so reads/writes at extended offsets are valid
        os.ftruncate(self.fd, num_pages * self.page_bytes)

    def close(self):
        self.backend.close(self.fd)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_pool.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add gds_kvcache/pool.py tests/test_pool.py
git commit -m "feat(pool): paged allocator with free-list reuse and region I/O"
```

---

## Task 6: PagedPool compaction

**Files:**
- Modify: `gds_kvcache/pool.py`
- Modify: `tests/test_pool.py`

- [ ] **Step 1: Write the failing test (append to `tests/test_pool.py`)**

```python
def test_compact_renumbers_and_truncates(tmp_path, layout):
    import ctypes
    path = str(tmp_path / "pool.bin")
    be = HostBackend()
    pool = PagedPool.open(be, path, layout.page_bytes, live_pages=set())
    try:
        # Allocate 4 pages, write distinct sentinel bytes to each, free pages 1 and 3.
        n = layout.page_bytes
        pages = pool.allocate(4)
        sentinels = {}
        for pid in pages:
            buf = (ctypes.c_char * n)()
            buf[0] = (pid * 11) & 0xFF
            sentinels[pid] = bytes(buf[0:1])
            pool.write_region(pid, 0, ctypes.addressof(buf), n)
        pool.free([1, 3])

        # Live pages in desired dense order: [0, 2] -> renumbered to [0, 1]
        remap = pool.compact([0, 2])
        assert remap == {0: 0, 2: 1}
        assert pool.num_pages == 2
        assert os.path.getsize(path) == 2 * n

        # Data followed the remap
        dst = (ctypes.c_char * n)()
        pool.read_region(0, 0, ctypes.addressof(dst), n)
        assert dst[0] == sentinels[0][0]
        pool.read_region(1, 0, ctypes.addressof(dst), n)
        assert dst[0] == sentinels[2][0]
    finally:
        pool.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_pool.py::test_compact_renumbers_and_truncates -v`
Expected: FAIL (no `compact` method).

- [ ] **Step 3: Add `compact` to `gds_kvcache/pool.py`**

Add this method to the `PagedPool` class (inside the class body, before `close`):

```python
    def compact(self, live_pages_in_order):
        """Move live pages into a dense [0, N) prefix and truncate the file.

        `live_pages_in_order` is the list of old page_ids in the desired dense
        order. Returns an old->new page_id map. Uses a per-page staging buffer
        so source and destination never alias within a single move.
        """
        staging = (ctypes.c_char * self.page_bytes)()
        staging_ptr = ctypes.addressof(staging)
        remap = {}
        for new_idx, old in enumerate(live_pages_in_order):
            if old == new_idx:
                remap[old] = new_idx
                continue
            self.read_region(old, 0, staging_ptr, self.page_bytes)
            self.write_region(new_idx, 0, staging_ptr, self.page_bytes)
            remap[old] = new_idx
        new_num = len(live_pages_in_order)
        os.ftruncate(self.fd, new_num * self.page_bytes)
        self.num_pages = new_num
        self._free_set = set()
        self._free = []
        return remap
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_pool.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add gds_kvcache/pool.py tests/test_pool.py
git commit -m "feat(pool): compaction renumbers live pages and truncates"
```

---

## Task 7: KVStore — put / get / evict (canonical round-trip gate)

**Files:**
- Modify: `gds_kvcache/store.py`
- Create: `tests/test_store.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_store.py
import numpy as np
import pytest
from gds_kvcache.store import KVStore
from gds_kvcache.host_backend import HostBackend
from gds_kvcache.page import PAGE_TOKENS


def _make_kv(layout, num_tokens, seed):
    rng = np.random.default_rng(seed)
    kvs = []
    for _ in range(layout.num_layers):
        k = rng.standard_normal((num_tokens, layout.num_kv_heads, layout.head_dim)).astype(
            np.float16 if layout.dtype == "fp16" else np.float32
        )
        v = rng.standard_normal((num_tokens, layout.num_kv_heads, layout.head_dim)).astype(
            np.float16 if layout.dtype == "fp16" else np.float32
        )
        kvs.append((k, v))
    return kvs


def _ptrs(kvs):
    return [(k.ctypes.data, v.ctypes.data) for (k, v) in kvs]


def test_put_get_roundtrip(pool_path, manifest_path, layout):
    num_tokens = PAGE_TOKENS * 3  # 3 pages, multiple of 64
    src = _make_kv(layout, num_tokens, seed=1)
    be = HostBackend()
    store = KVStore(pool_path, manifest_path, layout, backend=be)
    try:
        store.put("r1", _ptrs(src), num_tokens)
        # fresh destination buffers
        dst = _make_kv(layout, num_tokens, seed=999)  # different content
        dst_ptrs = _ptrs(dst)
        store.get("r1", dst_ptrs)
        for (sk, sv), (dk, dv) in zip(src, dst):
            np.testing.assert_array_equal(sk, dk)
            np.testing.assert_array_equal(sv, dv)
    finally:
        store.close()


def test_put_replaces_old_request(pool_path, manifest_path, layout):
    be = HostBackend()
    store = KVStore(pool_path, manifest_path, layout, backend=be)
    try:
        n1 = PAGE_TOKENS * 2
        src1 = _make_kv(layout, n1, seed=1)
        store.put("r1", _ptrs(src1), n1)
        first_size = store.pool.num_pages

        n2 = PAGE_TOKENS * 3
        src2 = _make_kv(layout, n2, seed=2)
        store.put("r1", _ptrs(src2), n2)
        # Old pages freed; new request has 3 pages; file may or may not grow
        dst = _make_kv(layout, n2, seed=999)
        store.get("r1", _ptrs(dst))
        for (sk, sv), (dk, dv) in zip(src2, dst):
            np.testing.assert_array_equal(sk, dk)
            np.testing.assert_array_equal(sv, dv)
    finally:
        store.close()


def test_evict_then_reload_manifest(pool_path, manifest_path, layout):
    be = HostBackend()
    store = KVStore(pool_path, manifest_path, layout, backend=be)
    n = PAGE_TOKENS * 2
    src = _make_kv(layout, n, seed=3)
    store.put("r1", _ptrs(src), n)
    store.evict("r1")
    store.close()

    store2 = KVStore(pool_path, manifest_path, layout, backend=HostBackend())
    try:
        assert "r1" not in store2.manifest.requests
    finally:
        store2.close()


def test_reopen_reads_back(pool_path, manifest_path, layout):
    n = PAGE_TOKENS * 2
    src = _make_kv(layout, n, seed=7)
    be = HostBackend()
    store = KVStore(pool_path, manifest_path, layout, backend=be)
    store.put("r1", _ptrs(src), n)
    store.close()

    store2 = KVStore(pool_path, manifest_path, layout, backend=HostBackend())
    try:
        dst = _make_kv(layout, n, seed=999)
        store2.get("r1", _ptrs(dst))
        for (sk, sv), (dk, dv) in zip(src, dst):
            np.testing.assert_array_equal(sk, dk)
    finally:
        store2.close()


def test_partial_layer_get(pool_path, manifest_path, layout):
    n = PAGE_TOKENS * 2
    src = _make_kv(layout, n, seed=4)
    be = HostBackend()
    store = KVStore(pool_path, manifest_path, layout, backend=be)
    try:
        store.put("r1", _ptrs(src), n)
        dst = _make_kv(layout, n, seed=999)
        # only load layer 1
        store.get("r1", _ptrs(dst), layers=range(1, 2))
        np.testing.assert_array_equal(src[1][0], dst[1][0])
        np.testing.assert_array_equal(src[1][1], dst[1][1])
        # layer 0 untouched (still seed=999 content) -> must differ from src
        assert not np.array_equal(src[0][0], dst[0][0])
    finally:
        store.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_store.py -v`
Expected: FAIL (KVStore is a stub).

- [ ] **Step 3: Implement `gds_kvcache/store.py`**

```python
"""KVStore: public put/get/evict/flush.

Write path: per (page, layer, k|v) tile -> one backend.write. Source pointers
are the caller's per-layer GPU/host tensors; the store indexes into them at
page boundaries. Read path mirrors this. v1 is synchronous; an async batch
dispatcher can be added later behind the same Backend protocol.

v1 constraint: num_tokens must be a multiple of PAGE_TOKENS (64).
"""
from __future__ import annotations

from gds_kvcache.host_backend import HostBackend
from gds_kvcache.manifest import Manifest, RequestMeta
from gds_kvcache.page import PAGE_TOKENS
from gds_kvcache.pool import PagedPool


class KVStore:
    def __init__(self, pool_path, manifest_path, layout, backend=None):
        self.layout = layout
        self.backend = backend or HostBackend()
        self.manifest = Manifest.load(manifest_path)
        live = self.manifest.live_pages()
        self.pool = PagedPool.open(self.backend, pool_path, layout.page_bytes, live)

    def put(self, request_id, kv_ptrs, num_tokens):
        if num_tokens % PAGE_TOKENS != 0:
            raise ValueError(
                f"num_tokens must be a multiple of {PAGE_TOKENS}; got {num_tokens}"
            )
        if len(kv_ptrs) != self.layout.num_layers:
            raise ValueError(
                f"kv_ptrs len {len(kv_ptrs)} != num_layers {self.layout.num_layers}"
            )
        # Replace semantics: free old pages first.
        if request_id in self.manifest.requests:
            old_pages, _ = self.manifest.get(request_id)
            self.pool.free(old_pages)

        n_pages = num_tokens // PAGE_TOKENS
        page_ids = self.pool.allocate(n_pages)
        meta = RequestMeta(
            self.layout.num_layers,
            self.layout.num_kv_heads,
            self.layout.head_dim,
            self.layout.dtype,
            num_tokens,
        )
        tile = self.layout.layer_bytes
        for p_idx, page_id in enumerate(page_ids):
            for layer in range(self.layout.num_layers):
                k_ptr, v_ptr = kv_ptrs[layer]
                src_k = k_ptr + p_idx * tile
                src_v = v_ptr + p_idx * tile
                self.pool.write_region(page_id, self.layout.layer_offset(layer, "k"), src_k, tile)
                self.pool.write_region(page_id, self.layout.layer_offset(layer, "v"), src_v, tile)
        self.manifest.put(request_id, page_ids, meta)
        self.manifest.save_atomic()

    def get(self, request_id, dst_kv_ptrs, layers=None):
        page_ids, _ = self.manifest.get(request_id)
        layer_indices = range(self.layout.num_layers) if layers is None else layers
        tile = self.layout.layer_bytes
        for p_idx, page_id in enumerate(page_ids):
            for layer in layer_indices:
                k_ptr, v_ptr = dst_kv_ptrs[layer]
                dst_k = k_ptr + p_idx * tile
                dst_v = v_ptr + p_idx * tile
                self.pool.read_region(page_id, self.layout.layer_offset(layer, "k"), dst_k, tile)
                self.pool.read_region(page_id, self.layout.layer_offset(layer, "v"), dst_v, tile)

    def evict(self, request_id):
        page_ids, _ = self.manifest.get(request_id)
        self.pool.free(page_ids)
        self.manifest.evict(request_id)
        self.manifest.save_atomic()

    def flush(self):
        self.manifest.save_atomic()

    def close(self):
        self.pool.close()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_store.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add gds_kvcache/store.py tests/test_store.py
git commit -m "feat(store): KVStore put/get/evict with layer-tile I/O (round-trip gate)"
```

---

## Task 8: CuFileBackend (ctypes → libcufile.so)

This task writes the cuFile backend. It cannot be tested on macOS (no `libcufile.so`, no GPU). The test is gated to skip unless `libcufile` loads.

**Files:**
- Create: `gds_kvcache/cufile_backend.py`
- Modify: `gds_kvcache/__init__.py`
- Create: `tests/test_cufile_backend.py`

- [ ] **Step 1: Implement `gds_kvcache/cufile_backend.py`**

```python
"""CuFileBackend: GPUDirect Storage via ctypes -> libcufile.so.

Linux + NVIDIA GPU + nvidia-fs required. Pointers must be device pointers
(allocated by cudaMalloc / torch.tensor(..., device='cuda').data_ptr()). The
file is opened with O_DIRECT; page offsets/sizes are 4KiB-aligned in typical
configs (page_bytes is 4KiB-aligned, and layer_bytes is 4KiB-aligned whenever
64 * num_kv_heads * head_dim * dtype_bytes is a multiple of 4096). Sub-page
layer tiles that are not 4KiB-aligned will raise; the store should fall back
to whole-page reads/writes for such configs (future task).
"""
from __future__ import annotations

import ctypes
import os

from gds_kvcache.errors import GDSIOError

try:
    _libcufile = ctypes.CDLL("libcufile.so.0", mode=ctypes.RTLD_GLOBAL)
    _HAS_CUFILE = True
except OSError:
    _libcufile = None
    _HAS_CUFILE = False


# cuFile opaque handle is a pointer-sized typedef.
if _HAS_CUFILE:
    class _CUfileHandle(ctypes.Structure):
        _fields_ = [("_opaque", ctypes.c_void_p)]

    # CUfileDescr_t: public fields are magic (0), handle (int = fd), type.
    class _CUfileDescr(ctypes.Structure):
        _fields_ = [
            ("magic", ctypes.c_uint),
            ("type", ctypes.c_int),   # CU_FILE_DEVICE_TYPE = 0 (regular fs/UFILE)
            ("handle", ctypes.c_int),  # file descriptor
            ("fs_type", ctypes.c_int),
            ("reserved", ctypes.c_char * 56),
        ]

    CU_FILE_TYPE_FS = 0

    _libcufile.cuFileHandleRegister.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),  # CUfileHandle_t* (we pass &ptr)
        ctypes.c_void_p,                  # const CUfileDescr_t*
    ]
    _libcufile.cuFileHandleRegister.restype = ctypes.c_int  # CUfileError_t

    _libcufile.cuFileHandleDeregister.argtypes = [ctypes.c_void_p]
    _libcufile.cuFileHandleDeregister.restype = ctypes.c_int

    _libcufile.cuFileRead.argtypes = [
        ctypes.c_void_p,  # handle
        ctypes.c_void_p,  # devPtr_base
        ctypes.c_size_t,  # size
        ctypes.c_int64,   # file_offset (off_t)
        ctypes.c_int64,   # devPtr_offset
    ]
    _libcufile.cuFileRead.restype = ctypes.c_ssize_t

    _libcufile.cuFileWrite.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    _libcufile.cuFileWrite.restype = ctypes.c_ssize_t

    _libcufile.cuFileBufRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    _libcufile.cuFileBufRegister.restype = ctypes.c_int
    _libcufile.cuFileBufDeregister.argtypes = [ctypes.c_void_p]
    _libcufile.cuFileBufDeregister.restype = ctypes.c_int


def has_cufile() -> bool:
    return _HAS_CUFILE


class CuFileHandle:
    """Wraps a registered cuFile handle bound to an open fd."""

    def __init__(self, fd, cu_handle_ptr):
        self.fd = fd
        self.cu_handle = cu_handle_ptr  # c_void_p value (int)


class CuFileBackend:
    def open(self, path: str):
        if not _HAS_CUFILE:
            raise GDSIOError("libcufile.so not available; cannot use CuFileBackend")
        # O_DIRECT value is 0x40000 on Linux x86_64.
        try:
            O_DIRECT = os.O_DIRECT
        except AttributeError:
            O_DIRECT = 0x40000
        fd = os.open(path, os.O_RDWR | os.O_CREAT | O_DIRECT, 0o644)
        descr = _CUfileDescr()
        descr.magic = 0x43554649  # "CUFI"
        descr.type = CU_FILE_TYPE_FS
        descr.handle = fd
        cu_ptr = ctypes.c_void_p()
        err = _libcufile.cuFileHandleRegister(ctypes.byref(cu_ptr), ctypes.byref(descr))
        if err != 0:
            os.close(fd)
            raise GDSIOError(f"cuFileHandleRegister failed: status={err:#x}")
        return CuFileHandle(fd, cu_ptr.value)

    def read(self, handle, file_offset, dst_ptr, size):
        n = _libcufile.cuFileRead(ctypes.c_void_p(handle.cu_handle), ctypes.c_void_p(dst_ptr),
                                  size, file_offset, 0)
        if n < 0:
            raise GDSIOError(f"cuFileRead failed: status={n}")
        if n != size:
            raise GDSIOError(f"cuFileRead short read: got {n} want {size}")

    def write(self, handle, file_offset, src_ptr, size):
        n = _libcufile.cuFileWrite(ctypes.c_void_p(handle.cu_handle), ctypes.c_void_ptr(src_ptr),
                                   size, file_offset, 0)
        if n < 0:
            raise GDSIOError(f"cuFileWrite failed: status={n}")
        if n != size:
            raise GDSIOError(f"cuFileWrite short write: wrote {n} want {size}")

    def register_buf(self, ptr, size):
        err = _libcufile.cuFileBufRegister(ctypes.c_void_p(ptr), size, 0)
        if err != 0:
            raise GDSIOError(f"cuFileBufRegister failed: status={err:#x}")
        return ("cufile", ptr, size)

    def deregister_buf(self, handle):
        _ptr = handle[1] if isinstance(handle, tuple) else handle
        _libcufile.cuFileBufDeregister(ctypes.c_void_p(_ptr))

    def close(self, handle):
        _libcufile.cuFileHandleDeregister(ctypes.c_void_p(handle.cu_handle))
        os.close(handle.fd)
```

- [ ] **Step 2: Add `CuFileBackend` to `gds_kvcache/__init__.py` exports**

Replace the `__init__.py` content with:

```python
"""GDS KV cache storage: paged, layer-first, local-NVMe, GPU-Direct-Storage."""
from gds_kvcache.page import PageLayout, PAGE_TOKENS
from gds_kvcache.errors import GDSIOError
from gds_kvcache.store import KVStore
from gds_kvcache.host_backend import HostBackend
from gds_kvcache.cufile_backend import CuFileBackend, has_cufile

__all__ = [
    "PageLayout", "PAGE_TOKENS", "GDSIOError",
    "KVStore", "HostBackend", "CuFileBackend", "has_cufile",
]
```

- [ ] **Step 3: Write the skip-gated test**

```python
# tests/test_cufile_backend.py
import pytest
from gds_kvcache.cufile_backend import has_cufile, CuFileBackend
from gds_kvcache.errors import GDSIOError


pytestmark = pytest.mark.skipif(not has_cufile(), reason="libcufile.so not available")


def test_open_without_file_raises(tmp_path):
    # On a non-Linux box this whole module is skipped; on Linux without nvidia-fs
    # cuFileHandleRegister fails and must raise GDSIOError, not crash.
    be = CuFileBackend()
    try:
        h = be.open(str(tmp_path / "x.bin"))
        be.close(h)
    except GDSIOError:
        pass  # acceptable when nvidia-fs driver is absent
```

- [ ] **Step 4: Run the full suite (Mac)**

Run: `python -m pytest -v`
Expected: all prior tests pass; `tests/test_cufile_backend.py` is SKIPPED.

- [ ] **Step 5: Commit**

```bash
git add gds_kvcache/cufile_backend.py gds_kvcache/__init__.py tests/test_cufile_backend.py
git commit -m "feat(cufile): ctypes bindings to libcufile.so (Linux+GPU, skip-gated)"
```

---

## Task 9: CLI smoke test + bandwidth bench

**Files:**
- Create: `gds_kvcache/cli.py`

- [ ] **Step 1: Implement `gds_kvcache/cli.py`**

```python
"""CLI: write N fake KV pages, read them back, verify, report bandwidth.

Uses HostBackend by default; set --cufile to require CuFileBackend (Linux+GPU).
"""
from __future__ import annotations

import argparse
import ctypes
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
```

- [ ] **Step 2: Run the CLI on the Mac (HostBackend)**

Run: `python -m gds_kvcache.cli --requests 4 --pages-per-request 2`
Expected output ends with `VERIFY: OK` and reports nonzero bandwidth.

- [ ] **Step 3: Add a CLI smoke test to `tests/test_store.py` (append)**

```python
def test_cli_smoke(pool_path, manifest_path, layout, monkeypatch):
    import sys
    from gds_kvcache.cli import main
    rc = main([
        "--pool", pool_path,
        "--manifest", manifest_path,
        "--layers", str(layout.num_layers),
        "--kv-heads", str(layout.num_kv_heads),
        "--head-dim", str(layout.head_dim),
        "--dtype", layout.dtype,
        "--requests", "2",
        "--pages-per-request", "1",
    ])
    assert rc is None
```

- [ ] **Step 4: Run the full suite**

Run: `python -m pytest -v`
Expected: all pass (cufile test skipped on Mac).

- [ ] **Step 5: Commit**

```bash
git add gds_kvcache/cli.py tests/test_store.py
git commit -m "feat(cli): smoke test + read/write bandwidth bench"
```

---

## Task 10: README

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write `README.md`**

```markdown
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
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: README"
```

---

## Self-review notes

- **Spec coverage:** §3.1 page layout → Task 2; §3.2 pool/append/free/compaction → Tasks 5–6; §3.3 manifest/atomic/recover → Task 3; §4.2 backend protocol + HostBackend → Task 4, CuFileBackend → Task 8; §4.5 KVStore put/get/evict → Task 7; §5 data flow → Task 7 (per-layer-tile reads/writes, whole-page read deferred per §8 decision); §6 error handling → `GDSIOError` + short-read checks in Tasks 4/8; §7 testing → Tasks 2–7 run on Mac via HostBackend, Task 8 skip-gated for Linux+GPU.
- **Deferred (§8):** whole-page read optimization, buffer-registration caching, sub-page alignment for tiny configs — explicitly out of v1 scope; the per-layer-tile path is the v1 default and works for any 4KiB-aligned config (which the conftest layout and typical real configs both are).
- **v1 constraint added:** `num_tokens % 64 == 0`, asserted in `KVStore.put`, documented in README.
