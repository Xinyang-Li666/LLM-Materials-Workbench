"""Explicit, conflict-preserving synchronization of SciCrucible Markdown."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from filelock import FileLock
from pydantic import AwareDatetime, Field, model_validator

from ..models import NonEmptyStr, Sha256Hex, StrictContract


class KnowledgeSyncAction(StrEnum):
    ADD = "add"
    UNCHANGED = "unchanged"
    UPDATE = "update"
    CANDIDATE = "candidate"
    ORPHAN = "orphan"
    INVALID = "invalid"


class KnowledgeSyncItem(StrictContract):
    relative_path: NonEmptyStr
    document_id: NonEmptyStr
    action: KnowledgeSyncAction
    source_hash: Sha256Hex | None = None
    target_hash: Sha256Hex | None = None
    baseline_hash: Sha256Hex | None = None
    diagnostic: NonEmptyStr | None = None


class KnowledgeSyncPlan(StrictContract):
    source_root: Path
    target_root: Path
    config_hash: Sha256Hex
    generated_at: AwareDatetime
    items: tuple[KnowledgeSyncItem, ...]
    plan_hash: Sha256Hex

    @model_validator(mode="after")
    def verify_hash(self) -> KnowledgeSyncPlan:
        if self.plan_hash != _plan_hash(self, exclude_hash=True):
            raise ValueError("sync plan hash mismatch")
        return self


class KnowledgeSyncReport(StrictContract):
    plan_hash: Sha256Hex
    applied: int = Field(ge=0)
    candidates: int = Field(ge=0)
    orphans: int = Field(ge=0)
    invalid: int = Field(ge=0)


class StaleSyncPlanError(RuntimeError):
    pass


def plan_scicrucible_sync(
    source_root: Path,
    target_root: Path,
    *,
    config_hash: str,
) -> KnowledgeSyncPlan:
    source = source_root.resolve(strict=False)
    target = target_root.resolve(strict=False)
    if not source.is_dir():
        raise ValueError("SciCrucible source root is unavailable")
    baseline = _load_state(target)
    scanned: dict[str, tuple[str, str]] = {}
    invalid: list[KnowledgeSyncItem] = []
    ids: dict[str, list[str]] = {}
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source).as_posix()
        if path.is_symlink():
            invalid.append(_invalid(relative, "SYMLINK_FORBIDDEN"))
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() != ".md":
            invalid.append(_invalid(relative, "FILE_TYPE_FORBIDDEN"))
            continue
        try:
            body = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            invalid.append(_invalid(relative, "MARKDOWN_UNREADABLE"))
            continue
        if not body.strip():
            invalid.append(_invalid(relative, "MARKDOWN_EMPTY"))
            continue
        document_id = _document_id(body, relative)
        digest = _hash(path)
        scanned[relative] = (document_id, digest)
        ids.setdefault(document_id, []).append(relative)
    duplicates = {item for paths in ids.values() if len(paths) > 1 for item in paths}
    items: list[KnowledgeSyncItem] = list(invalid)
    for relative, (document_id, source_hash) in scanned.items():
        if relative in duplicates:
            items.append(_invalid(relative, "DUPLICATE_DOCUMENT_ID", document_id))
            continue
        target_path = _safe_join(target, relative)
        target_hash = _hash(target_path) if target_path.is_file() else None
        baseline_hash = baseline.get(relative)
        if target_hash is None:
            action = KnowledgeSyncAction.ADD
        elif source_hash == target_hash:
            action = KnowledgeSyncAction.UNCHANGED
        elif baseline_hash is not None and target_hash == baseline_hash:
            action = KnowledgeSyncAction.UPDATE
        else:
            action = KnowledgeSyncAction.CANDIDATE
        items.append(
            KnowledgeSyncItem(
                relative_path=relative,
                document_id=document_id,
                action=action,
                source_hash=source_hash,
                target_hash=target_hash,
                baseline_hash=baseline_hash,
            )
        )
    for relative, baseline_hash in baseline.items():
        if relative not in scanned:
            target_path = _safe_join(target, relative)
            items.append(
                KnowledgeSyncItem(
                    relative_path=relative,
                    document_id=relative,
                    action=KnowledgeSyncAction.ORPHAN,
                    target_hash=_hash(target_path) if target_path.is_file() else None,
                    baseline_hash=baseline_hash,
                )
            )
    generated_at = datetime.now(UTC)
    ordered = tuple(sorted(items, key=lambda item: item.relative_path))
    draft = KnowledgeSyncPlan.model_construct(
        source_root=source,
        target_root=target,
        config_hash=config_hash,
        generated_at=generated_at,
        items=ordered,
        plan_hash="0" * 64,
    )
    return KnowledgeSyncPlan(
        source_root=source,
        target_root=target,
        config_hash=config_hash,
        generated_at=generated_at,
        items=ordered,
        plan_hash=_plan_hash(draft, exclude_hash=True),
    )


def apply_scicrucible_sync(plan: KnowledgeSyncPlan) -> KnowledgeSyncReport:
    target = plan.target_root.resolve(strict=False)
    target.mkdir(parents=True, exist_ok=True)
    applied = candidates = orphans = invalid = 0
    with FileLock(str(target / ".sync.lock")):
        state = _load_state(target)
        for item in plan.items:
            source_path = _safe_join(plan.source_root, item.relative_path)
            target_path = _safe_join(target, item.relative_path)
            if item.source_hash is not None and (
                not source_path.is_file() or _hash(source_path) != item.source_hash
            ):
                raise StaleSyncPlanError("STALE_SYNC_PLAN")
            current_target = _hash(target_path) if target_path.is_file() else None
            if current_target != item.target_hash:
                if (
                    item.action in {KnowledgeSyncAction.ADD, KnowledgeSyncAction.UPDATE}
                    and current_target == item.source_hash
                ):
                    assert item.source_hash is not None
                    state[item.relative_path] = item.source_hash
                    continue
                raise StaleSyncPlanError("STALE_SYNC_PLAN")
            if item.action is KnowledgeSyncAction.ADD:
                assert item.source_hash is not None
                _atomic_bytes(target_path, source_path.read_bytes())
                state[item.relative_path] = item.source_hash
                applied += 1
            elif item.action is KnowledgeSyncAction.UPDATE:
                assert item.source_hash is not None
                revision = target / ".revisions" / item.relative_path / str(item.target_hash)
                _atomic_bytes(revision, target_path.read_bytes())
                _atomic_bytes(target_path, source_path.read_bytes())
                state[item.relative_path] = item.source_hash
                applied += 1
            elif item.action is KnowledgeSyncAction.CANDIDATE:
                assert item.source_hash is not None
                candidate = (
                    target
                    / ".candidates"
                    / f"{item.relative_path}.{item.source_hash}.candidate"
                )
                _atomic_bytes(candidate, source_path.read_bytes())
                candidates += 1
            elif item.action is KnowledgeSyncAction.ORPHAN:
                orphans += 1
            elif item.action is KnowledgeSyncAction.INVALID:
                invalid += 1
        _atomic_bytes(
            target / ".sync-state.json",
            json.dumps(state, sort_keys=True).encode("utf-8"),
        )
    return KnowledgeSyncReport(
        plan_hash=plan.plan_hash,
        applied=applied,
        candidates=candidates,
        orphans=orphans,
        invalid=invalid,
    )


def _load_state(target: Path) -> dict[str, str]:
    path = target / ".sync-state.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return {str(key): str(value) for key, value in payload.items()}
    except (OSError, ValueError, AttributeError) as exc:
        raise ValueError("sync state is invalid") from exc


def _document_id(body: str, fallback: str) -> str:
    match = re.search(r"(?m)^document_id:\s*([A-Za-z0-9._-]+)\s*$", body)
    return match.group(1) if match else fallback


def _invalid(relative: str, diagnostic: str, document_id: str | None = None) -> KnowledgeSyncItem:
    return KnowledgeSyncItem(
        relative_path=relative,
        document_id=document_id or relative,
        action=KnowledgeSyncAction.INVALID,
        diagnostic=diagnostic,
    )


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safe_join(root: Path, relative: str) -> Path:
    base = root.resolve(strict=False)
    candidate = (base / relative).resolve(strict=False)
    if base not in candidate.parents:
        raise ValueError("sync path escapes root")
    return candidate


def _atomic_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _plan_hash(plan: KnowledgeSyncPlan, *, exclude_hash: bool) -> str:
    payload = plan.model_dump(mode="json", exclude={"plan_hash"} if exclude_hash else set())
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()
