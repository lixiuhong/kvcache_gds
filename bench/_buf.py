"""4KiB-aligned GPU/host buffer helpers for the bench scripts.

`AlignedBuf` owns a page-sized buffer that is 4KiB-aligned (cuFile requires
aligned devPtr + registered memory). GPU buffers come from torch (device='cuda');
host buffers come from numpy. Either way `.ptr` is a raw int address you can pass
to `PagedPool.read_region` / `write_region`.

`fill_page(page_id)` writes a deterministic pattern tagged with the page_id
(first 8 bytes = little-endian page_id signature, rest a byte pattern).
`verify_page(page_id)` checks the 8-byte signature so the reader can detect
wrong-page or wrong-offset reads.
"""
from __future__ import annotations

import struct

ALIGN = 4096


class AlignedBuf:
    def __init__(self, nbytes: int, gpu: bool = False):
        self.nbytes = nbytes
        self.gpu = gpu
        self._reg = None  # set by caller after backend.register_buf
        if gpu:
            import torch  # noqa: lazy
            self._torch = torch
            self._raw = torch.empty(nbytes + ALIGN, dtype=torch.uint8, device="cuda")
            base = self._raw.data_ptr()
            self._off = (ALIGN - (base % ALIGN)) % ALIGN
            self.ptr = base + self._off
        else:
            import numpy as np  # noqa: lazy
            self._np = np
            self._raw = np.empty(nbytes + ALIGN, dtype=np.uint8)
            base = int(self._raw.ctypes.data)
            self._off = (ALIGN - (base % ALIGN)) % ALIGN
            self.ptr = base + self._off

    def _seg(self):
        """The aligned region as a view (torch tensor or numpy array)."""
        return self._raw[self._off : self._off + self.nbytes]

    def fill_page(self, page_id: int) -> None:
        sig = struct.pack("<Q", page_id & 0xFFFFFFFFFFFFFFFF)
        bulk = (page_id * 17 + 5) & 0xFF
        seg = self._seg()
        if self.gpu:
            seg.fill_(bulk)
            seg[:8] = self._torch.tensor(list(sig), dtype=self._torch.uint8, device="cuda")
        else:
            seg[:] = bulk
            seg[:8] = self._np.frombuffer(sig, dtype=self._np.uint8)

    def _sig_bytes(self) -> bytes:
        if self.gpu:
            return self._seg()[:8].cpu().numpy().tobytes()
        return self._seg()[:8].tobytes()

    def verify_page(self, page_id: int) -> bool:
        sig = struct.pack("<Q", page_id & 0xFFFFFFFFFFFFFFFF)
        return self._sig_bytes() == sig
