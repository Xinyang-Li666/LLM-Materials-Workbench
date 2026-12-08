"""Hash-bound, rollback-safe text adaptation; preview does not authorize external writes."""

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Literal

from filelock import FileLock
from pydantic import field_validator

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from ..workflow.approval import content_hash


def bytes_hash(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _replace_bytes(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class MigrationChange(StrictContract):
    relative_path: NonEmptyStr
    before_hash: Sha256Hex | None
    after_text: str

    @field_validator("relative_path")
    @classmethod
    def relative_only(cls, value: str) -> str:
        path = Path(value)
        if path.is_absolute() or ".." in path.parts or path.drive:
            raise ValueError("migration target must remain relative to approved root")
        return value


class MigrationPreview(StrictContract):
    project_id: NonEmptyStr
    policy_hash: Sha256Hex
    approval_ref: NonEmptyStr
    prior_state: Literal["running", "paused", "other", "unknown"] = "unknown"
    changes: tuple[MigrationChange, ...]
    scientific_parameters_changed: Literal[False] = False
    resume_research: Literal[False] = False

    @property
    def content_hash(self) -> str:
        return content_hash(self.model_dump(mode="json"))


def apply_preview(
    root: Path, preview: MigrationPreview, *, approved_hash: str
) -> dict[str, object]:
    """Caller must hold filesystem authorization. Check every source before writing any."""
    if approved_hash != preview.content_hash:
        raise ValueError("exact migration approval required")
    root = root.resolve()
    if preview.prior_state in {"running", "unknown"}:
        raise ValueError("confirm project is not running before applying migration")
    targets = [(root / item.relative_path).resolve() for item in preview.changes]
    if any(not path.is_relative_to(root) for path in targets) or len(set(targets)) != len(targets):
        raise ValueError("migration paths escape root or repeat")
    with FileLock(root / ".co-research-migration.lock"):
        previous = [path.read_bytes() if path.exists() else None for path in targets]
        after = [item.after_text.encode("utf-8") for item in preview.changes]
        if previous == after:
            return {
                "status": "already_applied",
                "preview_hash": approved_hash,
                "research_resumed": False,
            }
        for raw, item in zip(previous, preview.changes, strict=True):
            if (bytes_hash(raw) if raw is not None else None) != item.before_hash:
                raise ValueError("migration source changed; regenerate and confirm preview")
        written: list[int] = []
        try:
            for index, (path, raw) in enumerate(zip(targets, after, strict=True)):
                path.parent.mkdir(parents=True, exist_ok=True)
                written.append(index)
                _replace_bytes(path, raw)
        except OSError:
            for index in reversed(written):
                raw = previous[index]
                if raw is None:
                    targets[index].unlink(missing_ok=True)
                else:
                    _replace_bytes(targets[index], raw)
            raise
        return {"status": "applied", "preview_hash": approved_hash, "research_resumed": False}
