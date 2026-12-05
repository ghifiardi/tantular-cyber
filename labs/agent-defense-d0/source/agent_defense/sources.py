"""Preserved source records: bytes read as data, digests verified at load."""

import json
import os

from .common import RecordError, check_keys, req_id, req_sha, req_str, sha256_hex

MAX_SOURCE_BYTES = 262144


class SourceStore:
    def __init__(self, records):
        self._records = dict(records)  # ref -> bytes

    @classmethod
    def load(cls, index_path):
        base = os.path.dirname(os.path.realpath(index_path))
        with open(index_path, encoding="utf-8") as f:
            idx = json.load(f)
        check_keys(idx, ("schema", "sources"), prefix="sources_invalid")
        if idx["schema"] != "tantular.d0.sources/v1" or not isinstance(idx["sources"], dict):
            raise RecordError("sources_invalid:schema_mismatch")
        records = {}
        for ref, ent in sorted(idx["sources"].items()):
            req_id(ref, "sources_invalid")
            check_keys(ent, ("path", "sha256"), prefix="sources_invalid")
            rel = req_str(ent["path"], "sources_invalid", 256)
            req_sha(ent["sha256"], "sources_invalid")
            full = os.path.realpath(os.path.join(base, rel))
            if os.path.isabs(rel) or not full.startswith(base + os.sep):
                raise RecordError("sources_invalid:path_escape")
            if os.path.islink(os.path.join(base, rel)):
                raise RecordError("sources_invalid:symlink")
            with open(full, "rb") as f:
                data = f.read(MAX_SOURCE_BYTES + 1)
            if len(data) > MAX_SOURCE_BYTES:
                raise RecordError("sources_invalid:bound_exceeded")
            if sha256_hex(data) != ent["sha256"]:
                raise RecordError("sources_invalid:digest_mismatch")
            records[ref] = data
        return cls(records)

    def get(self, ref):
        return self._records[ref]

    def check(self, ref, digest):
        """Return None when the citation matches a preserved record, else a problem code."""
        if ref not in self._records:
            return "unknown"
        if sha256_hex(self._records[ref]) != digest:
            return "digest_mismatch"
        return None

    def refs(self):
        return sorted(self._records)
