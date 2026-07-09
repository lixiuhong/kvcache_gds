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
