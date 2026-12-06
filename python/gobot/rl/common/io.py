"""Pure file I/O and canonical hashing helpers shared across RL workflows."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def atomic_json(path: str | Path, value: Any) -> None:
    """Write formatted JSON via a sibling temporary file and atomic replace."""
    target = Path(path)
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temp.replace(target)


def sha256_file(path: str | Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute a streaming SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    """Compute a deterministic SHA-256 hex digest of a JSON-serializable object."""
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


__all__ = [
    "atomic_json",
    "sha256_file",
    "sha256_json",
]
