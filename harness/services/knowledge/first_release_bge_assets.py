"""Read-only candidate preflight for the pinned BGE-M3 dense CPU assets.

This checks a dedicated, already isolated directory; it does not lock the tree,
prove safe deserialization, or authorize loading. Keep the verified directory
protected against writes/replacement through use. No model library is imported.
"""

import os
import re
import stat
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from types import MappingProxyType

BGE_MODEL_ID = "BAAI/bge-m3"
BGE_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"

# Payload SHA-256 values, not Git blob IDs. Weight/tokenizer pins come from
# harness/ops/first-release-bge-source.md; config SHA-256s were recorded after
# checking the same bytes against those Git blobs (first-release-bge-public-config-pins.json).
# Per first-release-bge-load-boundary.md, omit the optional SentencePiece fallback
# and all other extras. The pinned tokenizer.json is required, never a fallback.
_PINNED = MappingProxyType({
    "config.json": (687, "26159e7ad065073448460117eb24b7a4572f6f4e78eadff65dc0a11c052449fa"),
    "modules.json": (349, "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf"),
    "1_Pooling/config.json": (
        191, "e54c164a07274f2eb45bb724f54a79d1efcc90c41573887cd9a29aeee0597352"
    ),
    "config_sentence_transformers.json": (
        123, "1eef72430e7194a1e59680e635aed81ffa083f05668dbc5bb1c56c04c0999c38"
    ),
    "sentence_bert_config.json": (
        54, "eb9b44b13c0f52a3b3685c3b1cbdea1ba8b04bea123b98f61610048940776eb1"
    ),
    "tokenizer_config.json": (
        444, "a62b2b6784f990259fddef5f16388693a8043be4f69179e6a5257eeb3f9abac4"
    ),
    "special_tokens_map.json": (
        964, "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835"
    ),
    "tokenizer.json": (
        17_098_108, "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08"
    ),
    "pytorch_model.bin": (
        2_271_145_830, "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"
    ),
})
_POOL = "1_Pooling"
_ROOT_NAMES = frozenset({_POOL, *(name for name in _PINNED if "/" not in name)})
_CHUNK = 1024 * 1024


class BgeAssetVerificationError(ValueError):
    """The candidate did not satisfy the pinned asset boundary."""


def _manifest(override: Mapping[str, tuple[int, str]] | None) -> dict[str, tuple[int, str]]:
    values = _PINNED if override is None else dict(override)
    if values.keys() != _PINNED.keys():
        raise BgeAssetVerificationError("manifest must contain exactly the fixed runtime assets")
    result = {}
    for name in _PINNED:  # Keep the large weight file last regardless of injected ordering.
        spec = values[name]
        if not isinstance(spec, tuple) or len(spec) != 2:
            raise BgeAssetVerificationError(f"invalid size or SHA-256 for {name}")
        size, digest = spec
        if type(size) is not int or size <= 0 or not isinstance(digest, str) or not re.fullmatch(
            r"[0-9a-f]{64}", digest
        ):
            raise BgeAssetVerificationError(f"invalid size or SHA-256 for {name}")
        result[name] = (size, digest)
    return result


def _candidate_path(candidate: str | os.PathLike[str]) -> Path:
    raw = os.fspath(candidate)
    if not isinstance(raw, str) or "\0" in raw:
        raise BgeAssetVerificationError("candidate requires a canonical absolute directory")
    root = Path(raw)
    if not root.is_absolute() or len(root.parts) < 2 or str(root) != raw or ".." in root.parts:
        raise BgeAssetVerificationError("candidate requires a canonical absolute directory")
    if os.name == "nt":
        if not re.fullmatch(r"[A-Z]:\\", root.anchor) or any(
            part.endswith((".", " "))
            or re.search(r'[<>:"|?*\x00-\x1f]', part)
            or PureWindowsPath(part).is_reserved()
            for part in root.parts[1:]
        ):
            raise BgeAssetVerificationError("candidate requires a canonical local drive path")
        # Reject network mappings and non-fixed drives, not just explicit UNC paths.
        import ctypes

        if ctypes.windll.kernel32.GetDriveTypeW(root.anchor) != 3:  # DRIVE_FIXED
            raise BgeAssetVerificationError("candidate requires a fixed local drive")
    elif root.anchor != "/":
        raise BgeAssetVerificationError("candidate requires a canonical absolute directory")
    return root


def _lstat(path: Path) -> os.stat_result:
    if os.name == "nt":
        # Python lstat treats some non-name-surrogate reparse points as stat.
        # Check the Windows attributes before asking Python for the file identity.
        import ctypes

        attributes = ctypes.windll.kernel32.GetFileAttributesW(str(path))
        if attributes == -1 or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise BgeAssetVerificationError("candidate entry unavailable or reparse point")
    return path.lstat()


def _check_streams(path: Path) -> None:
    if os.name != "nt":
        return
    # Directory enumeration does not report NTFS alternate data streams.
    import ctypes
    from ctypes import wintypes

    class StreamData(ctypes.Structure):
        _fields_ = [("size", ctypes.c_longlong), ("name", wintypes.WCHAR * (260 + 36))]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    first, next_, close = kernel.FindFirstStreamW, kernel.FindNextStreamW, kernel.FindClose
    first.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(StreamData), wintypes.DWORD)
    first.restype = wintypes.HANDLE
    next_.argtypes = (wintypes.HANDLE, ctypes.POINTER(StreamData))
    close.argtypes = (wintypes.HANDLE,)
    data = StreamData()
    handle = first(str(path), 0, ctypes.byref(data), 0)
    eof = 38  # ERROR_HANDLE_EOF (no streams for an ordinary directory)
    if handle == wintypes.HANDLE(-1).value:
        if ctypes.get_last_error() != eof:
            raise BgeAssetVerificationError("cannot inspect candidate data streams")
        return
    try:
        if data.name != "::$DATA" or next_(handle, ctypes.byref(data)):
            raise BgeAssetVerificationError("candidate has a non-allowlisted data stream")
        if ctypes.get_last_error() != eof:
            raise BgeAssetVerificationError("cannot inspect candidate data streams")
    finally:
        close(handle)


def _identity(info: os.stat_result, *, directory: bool) -> tuple[int, int]:
    has_type = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
    if (
        not has_type
        or not info.st_ino
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        or (not directory and info.st_nlink != 1)
    ):
        raise BgeAssetVerificationError("candidate has an unsafe file or directory identity")
    return info.st_dev, info.st_ino


def _file_stamp(info: os.stat_result) -> tuple[int, ...]:
    # On Windows CPython 3.12, lstat can report creation time as st_ctime_ns
    # while fstat reports change time. Compare the shared birth-time field across
    # APIs, and retain the raw ctime for comparisons made using the same API.
    shared_time = info.st_ctime_ns
    if os.name == "nt":
        shared_time = getattr(info, "st_birthtime_ns", shared_time)
    return (
        *_identity(info, directory=False),
        info.st_size,
        info.st_mtime_ns,
        shared_time,
        info.st_ctime_ns,
    )


def _check_names(folder: Path, expected: frozenset[str]) -> None:
    missing = set(expected)
    with os.scandir(folder) as entries:
        for entry in entries:
            if entry.name not in missing:  # Deliberately case-sensitive, even on Windows.
                raise BgeAssetVerificationError("candidate has a non-allowlisted entry")
            missing.remove(entry.name)
    if missing:
        raise BgeAssetVerificationError("candidate missing entries: " + ", ".join(sorted(missing)))


def _inspect_tree(
    root: Path, specs: Mapping[str, tuple[int, str]]
) -> tuple[tuple[tuple[int, int], ...], dict[str, tuple[int, ...]]]:
    lineage = (*reversed(root.parents), root)
    parents = tuple(_identity(_lstat(path), directory=True) for path in lineage)
    # Use the OS's spelling after checking ancestors for redirection. In particular,
    # Windows long names and exact casing must not compare via WindowsPath.__eq__.
    if str(root.resolve(strict=True)) != str(root):
        raise BgeAssetVerificationError("candidate path is not canonical")
    _check_streams(root)
    _check_names(root, _ROOT_NAMES)
    pool = root / _POOL
    pool_id = _identity(_lstat(pool), directory=True)
    volume = parents[-1][0]
    if pool_id[0] != volume:
        raise BgeAssetVerificationError("candidate pooling directory is on another volume")
    _check_streams(pool)
    _check_names(pool, frozenset({"config.json"}))
    files = {}
    for name, (size, _) in specs.items():
        path = root / name
        stamp = _file_stamp(_lstat(path))
        if stamp[0] != volume or stamp[2] != size:
            raise BgeAssetVerificationError(f"unexpected volume or size for {name}")
        _check_streams(path)
        files[name] = stamp
    return (*parents, pool_id), files


def _verify_file(path: Path, name: str, stamp: tuple[int, ...], expected: str) -> None:
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    digest = sha256()
    with os.fdopen(os.open(path, flags), "rb", buffering=0) as stream:
        opened_stamp = _file_stamp(os.fstat(stream.fileno()))
        if opened_stamp[:-1] != stamp[:-1]:
            raise BgeAssetVerificationError(f"file identity changed before reading {name}")
        remaining = stamp[2]
        while remaining:
            data = stream.read(min(remaining, _CHUNK))
            if not data:
                raise BgeAssetVerificationError(f"file size changed while reading {name}")
            digest.update(data)
            remaining -= len(data)
        if stream.read(1) or _file_stamp(os.fstat(stream.fileno())) != opened_stamp:
            raise BgeAssetVerificationError(f"file identity or size changed while reading {name}")
    if digest.hexdigest() != expected:
        raise BgeAssetVerificationError(f"SHA-256 mismatch for {name}")


def verify_bge_candidate(
    candidate: str | os.PathLike[str], *, manifest: Mapping[str, tuple[int, str]] | None = None
) -> Path:
    """Return the canonical candidate directory if every pinned asset verifies.

    A caller selects the dedicated directory independently of any request subject.
    The optional manifest is only for trusted, independently synthetic tests; never
    derive it from a request, the candidate itself, or a file inside the candidate.
    """
    specs = _manifest(manifest)
    try:
        root = _candidate_path(candidate)
        snapshot = _inspect_tree(root, specs)
        for name, (_, digest) in specs.items():
            _verify_file(root / name, name, snapshot[1][name], digest)
        if _inspect_tree(root, specs) != snapshot:
            raise BgeAssetVerificationError("candidate identity changed during verification")
    except (OSError, RuntimeError) as exc:
        raise BgeAssetVerificationError("cannot safely inspect candidate assets") from exc
    return root
