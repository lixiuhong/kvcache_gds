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
