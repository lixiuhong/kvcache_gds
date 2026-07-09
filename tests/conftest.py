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
