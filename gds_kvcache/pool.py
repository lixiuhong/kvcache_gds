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
        self._free_set = set(range(num_pages)) - set(live_pages)
        self._free = sorted(self._free_set)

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

    def _grow_file(self, num_pages):
        # ftruncate to the new size so reads/writes at extended offsets are valid
        os.ftruncate(self.fd, num_pages * self.page_bytes)

    def close(self):
        self.backend.close(self.fd)
