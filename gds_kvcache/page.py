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
