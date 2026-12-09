"""Small file helpers shared by the store reader and the experiment tooling (stdlib only).

Full-content sha256 digests (files and whole directories, with a size/mtime-keyed sidecar cache) and atomic writes.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path

__all__ = ["file_sha256", "directory_file_sha256s", "directory_content_sha256", "atomic_write", "atomic_write_bytes"]

_DIGEST_SIDECAR = ".tyler_content_sha256.json"
_HASH_CHUNK = 1 << 20


def file_sha256(path: Path | str) -> str:
    """Full-content sha256 of one file, read in 1 MB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_HASH_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write ``payload`` to a unique temporary file, then rename it onto ``path``."""
    # uuid (not just pid): concurrent writers on different hosts may share a pid
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def atomic_write(dst: Path, write) -> Path:
    """Run ``write(tmp_path)`` then rename onto ``dst`` (a killed process never leaves a partial ``dst``)."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp{os.getpid()}")
    try:
        write(tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()
    return dst


def directory_file_sha256s(directory: Path | str, *, pattern: str = "**/*.parquet") -> dict[str, str]:
    """Full-content sha256 of every file matching ``pattern`` in ``directory``.

    Returns ``{relative posix path: hex digest}`` (sorted by path). Per-file
    digests are cached in a JSON sidecar (``.tyler_content_sha256.json`` in
    ``directory``) keyed by ``(relative path, size, mtime_ns)``, so unchanged
    multi-GB stores are not re-read; an unwritable directory simply skips the
    cache. The sidecar holds the entries of the most recent ``pattern``.
    """
    root = Path(directory)
    if not root.is_dir():
        raise OSError(f"not a directory: {root}")
    sidecar = root / _DIGEST_SIDECAR
    try:
        cache = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
        if not isinstance(cache, dict):
            cache = {}
    except (OSError, json.JSONDecodeError):
        cache = {}
    entries: dict[str, str] = {}
    fresh: dict = {}
    for path in sorted(root.glob(pattern)):
        if not path.is_file() or path.name == _DIGEST_SIDECAR:
            continue
        rel = path.relative_to(root).as_posix()
        st = path.stat()
        key = f"{rel}|{st.st_size}|{st.st_mtime_ns}"
        digest = cache.get(key)
        if not isinstance(digest, str):
            digest = file_sha256(path)
        fresh[key] = digest
        entries[rel] = digest
    if fresh != cache:
        try:
            atomic_write_bytes(sidecar, json.dumps(fresh, indent=0, sort_keys=True).encode())
        except OSError:
            pass
    return entries


def directory_content_sha256(directory: Path | str, *, pattern: str = "**/*.parquet") -> str:
    """Full-content sha256 over every file matching ``pattern`` in ``directory``.

    Each file is hashed completely; the result hashes the sorted
    ``(relative path, file digest)`` list, so any byte change, added or removed
    file changes it. Per-file digests are cached (:func:`directory_file_sha256s`).
    """
    entries = directory_file_sha256s(directory, pattern=pattern)
    payload = "\n".join(f"{rel}={digest}" for rel, digest in entries.items())
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
