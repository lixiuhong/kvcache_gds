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
