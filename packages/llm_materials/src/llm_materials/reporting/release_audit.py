"""Conservative safeguards against publishing restricted research assets."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from ..contracts.common import NonEmptyStr, StrictContract

ViolationCode = Literal[
    "CREDENTIAL_MATERIAL",
    "DP_MODEL_BINARY",
    "FULL_TEXT_DOCUMENT",
    "PRIVATE_RESEARCH_DATA",
    "PARSED_KNOWLEDGE_CACHE",
    "PRIVATE_METHOD_CARD",
    "UNLICENSED_RATING_DATA",
    "USER_KNOWLEDGE_PATH",
    "LOCAL_CONFIGURATION",
]

_IGNORED_DIRECTORIES = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
}
_USER_KNOWLEDGE_SEGMENTS = {"wiki", "raw", "brainstorming", "manuscripts", "references"}
_PRIVATE_DATA_SEGMENTS = {"private-data", "private_data"}
_PARSED_CACHE_SEGMENTS = {"parsed-cache", "parsed_cache", "parse-cache", "parse_cache"}
_PRIVATE_METHOD_SEGMENTS = {"private-method-cards", "private_method_cards"}
_MODEL_SUFFIXES = {".ckpt", ".onnx", ".pb", ".pth", ".pt"}
_FULL_TEXT_SUFFIXES = {".epub", ".mobi", ".pdf"}
_PRIVATE_KEY_FILENAMES = {"id_dsa", "id_ecdsa", "id_ed25519", "id_rsa"}
_PRIVATE_KEY_BOUNDARIES = (
    (b"-----BEGIN OPENSSH PRIVATE KEY-----", b"-----END OPENSSH PRIVATE KEY-----"),
    (b"-----BEGIN PRIVATE KEY-----", b"-----END PRIVATE KEY-----"),
    (b"-----BEGIN RSA PRIVATE KEY-----", b"-----END RSA PRIVATE KEY-----"),
)
_ALLOWED_SYNTHETIC_FIXTURES = {"tests/fixtures/knowledge/sample.pdf"}


class ReleaseViolation(StrictContract):
    code: ViolationCode
    path: NonEmptyStr
    reason: NonEmptyStr


class ReleaseAuditReport(StrictContract):
    scanned_files: Annotated[int, Field(ge=0)]
    violations: tuple[ReleaseViolation, ...]
    passed: bool

    @model_validator(mode="after")
    def require_consistent_status(self) -> ReleaseAuditReport:
        if self.passed != (not self.violations):
            raise ValueError("release audit status must match its violations")
        return self


def audit_release_tree(root: Path) -> ReleaseAuditReport:
    """Scan a prospective public tree without following ignored build metadata."""
    if not root.is_dir():
        raise ValueError("release audit root must be an existing directory")
    violations: list[ReleaseViolation] = []
    scanned_files = 0
    for current, directories, filenames in os.walk(root):
        directories[:] = sorted(name for name in directories if name not in _IGNORED_DIRECTORIES)
        current_path = Path(current)
        for filename in sorted(filenames):
            path = current_path / filename
            relative = path.relative_to(root)
            scanned_files += 1
            violation = _inspect_file(path, relative)
            if violation is not None:
                violations.append(violation)
    ordered = tuple(sorted(violations, key=lambda item: (item.path, item.code)))
    return ReleaseAuditReport(
        scanned_files=scanned_files,
        violations=ordered,
        passed=not ordered,
    )


def audit_tracked_release_tree(root: Path) -> ReleaseAuditReport:
    """Audit exactly the files Git would contribute, including any tracked private file."""
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            check=True,
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("tracked release audit requires a readable Git worktree") from exc
    violations: list[ReleaseViolation] = []
    files = [item for item in result.stdout.decode("utf-8").split("\0") if item]
    for value in sorted(files):
        relative = Path(value)
        path = root / relative
        if not path.is_file():
            continue
        violation = _inspect_file(path, relative)
        if violation is not None:
            violations.append(violation)
    ordered = tuple(sorted(violations, key=lambda item: (item.path, item.code)))
    return ReleaseAuditReport(
        scanned_files=len(files),
        violations=ordered,
        passed=not ordered,
    )


def _inspect_file(path: Path, relative: Path) -> ReleaseViolation | None:
    normalized = relative.as_posix()
    if normalized in _ALLOWED_SYNTHETIC_FIXTURES:
        return None
    lower_name = path.name.lower()
    lower_parts = {part.lower() for part in relative.parts[:-1]}
    top_level = relative.parts[0].lower()
    suffix = path.suffix.lower()
    if top_level == ".local" or lower_name.endswith(".local-config.json") or lower_name in {
        "config.local.json",
        "local-config.json",
        "local_config.json",
    }:
        return _violation(
            "LOCAL_CONFIGURATION",
            normalized,
            "private local configuration cannot enter the public package",
        )
    if lower_name in _PRIVATE_KEY_FILENAMES or _contains_private_key(path):
        return _violation("CREDENTIAL_MATERIAL", normalized, "private key material is forbidden")
    if suffix == ".json" and _contains_json_credential(path):
        return _violation(
            "CREDENTIAL_MATERIAL",
            normalized,
            "credential references or values are forbidden",
        )
    if suffix in _MODEL_SUFFIXES:
        return _violation("DP_MODEL_BINARY", normalized, "model binaries must remain user supplied")
    if lower_name in {"journal-ratings.xls", "journal-ratings.xlsx"}:
        return _violation(
            "UNLICENSED_RATING_DATA",
            normalized,
            "journal rating data needs independent provenance and redistribution permission",
        )
    if suffix in _FULL_TEXT_SUFFIXES or lower_parts & {"papers", "books"}:
        return _violation(
            "FULL_TEXT_DOCUMENT",
            normalized,
            "paper and book full text cannot enter the public package",
        )
    if top_level == "database" or lower_parts & _PRIVATE_DATA_SEGMENTS:
        return _violation(
            "PRIVATE_RESEARCH_DATA",
            normalized,
            "private research databases cannot enter the public package",
        )
    if lower_parts & _PARSED_CACHE_SEGMENTS:
        return _violation(
            "PARSED_KNOWLEDGE_CACHE",
            normalized,
            "parsed full-text caches cannot enter the public package",
        )
    if lower_parts & _PRIVATE_METHOD_SEGMENTS:
        return _violation(
            "PRIVATE_METHOD_CARD",
            normalized,
            "project-private method cards cannot enter the public package",
        )
    if top_level in _USER_KNOWLEDGE_SEGMENTS:
        return _violation(
            "USER_KNOWLEDGE_PATH",
            normalized,
            "personal knowledge-base content cannot enter the public package",
        )
    return None


def _contains_private_key(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            prefix = stream.read(4096)
    except OSError:
        return False
    lines = set(prefix.splitlines())
    return any(begin in lines and end in lines for begin, end in _PRIVATE_KEY_BOUNDARIES)


def _contains_json_credential(path: Path) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False

    sensitive = {"api_key", "private_key_path", "token", "secret"}

    def visit(value: object) -> bool:
        if isinstance(value, dict):
            return any(
                (
                    str(key).lower() in sensitive
                    and isinstance(item, str)
                    and bool(item.strip())
                )
                or visit(item)
                for key, item in value.items()
            )
        if isinstance(value, list):
            return any(visit(item) for item in value)
        return False

    return visit(payload)


def _violation(code: ViolationCode, path: str, reason: str) -> ReleaseViolation:
    return ReleaseViolation(code=code, path=path, reason=reason)
