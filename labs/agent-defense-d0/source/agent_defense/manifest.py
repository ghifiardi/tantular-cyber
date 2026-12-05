"""Exact-inventory SHA-256 manifests. Only the root MANIFEST.sha256 is excluded; nested
manifests are listed. Symlinks and escaping paths are rejected. A manifest is later
integrity metadata, not proof of what executed."""

import hashlib
import os
import re

NAME = "MANIFEST.sha256"
_LINE = re.compile(r"^([0-9a-f]{64})  (.+)$")


def _hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inventory(root):
    """Sorted relative file paths ('/' separated). Raises ValueError on symlinks."""
    root = os.path.realpath(root)
    files = []
    for dp, dn, fn in os.walk(root, followlinks=False):
        for d in dn:
            if os.path.islink(os.path.join(dp, d)):
                raise ValueError(f"symlink:{os.path.relpath(os.path.join(dp, d), root)}")
        dn.sort()
        for f in sorted(fn):
            full = os.path.join(dp, f)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            if os.path.islink(full):
                raise ValueError(f"symlink:{rel}")
            if rel != NAME:
                files.append(rel)
    return sorted(files)


def write_manifest(root):
    files = inventory(root)
    body = "".join(f"{_hash(os.path.join(root, p))}  {p}\n" for p in files)
    fd = os.open(os.path.join(root, NAME), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(body)
    return len(files)


def _bad_path(p):
    parts = p.split("/")
    return p.startswith("/") or "\\" in p or any(x in ("", ".", "..") for x in parts) or p == NAME


def verify_manifest(root):
    problems = []
    listed = {}
    with open(os.path.join(root, NAME), encoding="utf-8") as f:
        text = f.read()
    if text and not text.endswith("\n"):
        problems.append("truncated_manifest")
    for line in text.splitlines():
        m = _LINE.match(line)
        if not m:
            problems.append("bad_line")
            continue
        h, p = m.groups()
        if _bad_path(p):
            problems.append(f"bad_path:{p}")
            continue
        if p in listed:
            problems.append(f"duplicate:{p}")
        listed[p] = h
    try:
        actual = set(inventory(root))
    except ValueError as e:
        return False, sorted([*problems, str(e)])
    for p in sorted(actual - set(listed)):
        problems.append(f"unlisted:{p}")
    for p in sorted(set(listed) - actual):
        problems.append(f"missing:{p}")
    for p in sorted(set(listed) & actual):
        if _hash(os.path.join(root, p)) != listed[p]:
            problems.append(f"hash_mismatch:{p}")
    return (not problems), sorted(problems)
