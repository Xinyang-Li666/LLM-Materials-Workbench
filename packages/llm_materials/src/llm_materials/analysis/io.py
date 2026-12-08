"""Exact-byte artifact utilities for deterministic analysis."""

import hashlib
from pathlib import Path


def sha256_file(path: Path) -> str:
    """Hash an analysis artifact without newline or encoding normalization."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
