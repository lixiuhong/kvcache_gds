"""Manifest: request_id -> [page_id, ...] with per-request metadata.

Persisted atomically (write .tmp, fsync, os.replace). On load, a stale/corrupt
.tmp is ignored so a crash mid-save never corrupts the last good state.
`page_id` is the page's index into the pool file (offset = page_id * page_bytes);
the manifest never stores offsets directly.
"""
from __future__ import annotations

import json
import os

from gds_kvcache.errors import GDSManifestError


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
        """Load a manifest from `path`.

        - Missing file or empty file -> fresh empty manifest (new pool).
        - Existing non-empty file that fails to parse -> raise (the file is
          genuinely corrupt; silently treating it as empty would lose data).
        - A stale `.tmp` from a crashed save is ignored and removed.
        """
        m = cls(path)
        tmp = path + ".tmp"
        if os.path.exists(path):
            with open(path) as f:
                raw = f.read()
            if raw.strip():
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError as e:
                    raise GDSManifestError(
                        f"manifest {path} is not valid JSON ({e.msg} at "
                        f"line {e.lineno} col {e.colno}); delete it to start fresh."
                    ) from e
                for rid, entry in data.get("requests", {}).items():
                    m.requests[rid] = (list(entry["page_ids"]), RequestMeta.from_dict(entry["meta"]))
        # Clean up a stale tmp if present (best-effort)
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        return m
