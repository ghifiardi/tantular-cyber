"""Strict, bounded record helpers shared by D0 modules."""

import hashlib
import json
import re

MAX_RECORD_BYTES = 65536
MAX_STRING = 4096
MAX_LIST = 32
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
DNS_RE = re.compile(
    r"^(?=.{1,253}$)[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)+$"
)


class RecordError(Exception):
    """Fail-closed validation error carrying a stable code."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_hex(data):
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def digest_obj(obj):
    return sha256_hex(canonical_json(obj))


def check_keys(d, required, optional=(), prefix="record_invalid"):
    if not isinstance(d, dict):
        raise RecordError(f"{prefix}:bad_type")
    keys = set(d)
    if keys - set(required) - set(optional):
        raise RecordError(f"{prefix}:unknown_field")
    if set(required) - keys:
        raise RecordError(f"{prefix}:missing_field")


def req_str(v, prefix="record_invalid", max_len=MAX_STRING, allow_empty=False):
    if not isinstance(v, str):
        raise RecordError(f"{prefix}:bad_type")
    if len(v) > max_len:
        raise RecordError(f"{prefix}:bound_exceeded")
    if not allow_empty and not v:
        raise RecordError(f"{prefix}:bad_value")
    return v


def req_id(v, prefix="record_invalid"):
    req_str(v, prefix, 64)
    if not ID_RE.match(v):
        raise RecordError(f"{prefix}:bad_value")
    return v


def req_int(v, prefix="record_invalid", lo=0, hi=2**53):
    if type(v) is not int:  # bool is rejected deliberately
        raise RecordError(f"{prefix}:bad_type")
    if not lo <= v <= hi:
        raise RecordError(f"{prefix}:bad_value")
    return v


def req_sha(v, prefix="record_invalid"):
    req_str(v, prefix, 64)
    if not SHA_RE.match(v):
        raise RecordError(f"{prefix}:bad_value")
    return v


def req_list(v, prefix="record_invalid", max_len=MAX_LIST, allow_empty=True):
    if not isinstance(v, list):
        raise RecordError(f"{prefix}:bad_type")
    if len(v) > max_len:
        raise RecordError(f"{prefix}:bound_exceeded")
    if not allow_empty and not v:
        raise RecordError(
            f"{prefix}:missing_scope" if prefix.startswith("engagement") else f"{prefix}:bad_value"
        )
    return v


def req_dns(v, prefix="record_invalid"):
    req_str(v, prefix, 253)
    if not DNS_RE.match(v):
        raise RecordError(f"{prefix}:bad_value")
    return v


def bounded_size(obj):
    try:
        return len(canonical_json(obj).encode("utf-8")) <= MAX_RECORD_BYTES
    except (TypeError, ValueError):
        return False
