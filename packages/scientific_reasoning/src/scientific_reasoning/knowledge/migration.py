"""Deterministic, non-destructive migration of legacy knowledge pages."""

from __future__ import annotations

import hashlib
import json
import os
from enum import StrEnum
from pathlib import Path
from typing import TypedDict, cast
from uuid import uuid4

from pydantic import Field

from ..models import StrictContract
from .markdown import MarkdownKnowledgePage, render_markdown

_MIGRATION_VERSION = 1


class _MigrationManifest(TypedDict):
    version: int
    applied: dict[str, str]


class MigrationAction(StrEnum):
    PRESERVE_MARKDOWN = "preserve_markdown"
    CONVERT_JSON = "convert_json"


class MigrationItem(StrictContract):
    source_path: Path
    target_path: Path | None
    source_hash: str
    action: MigrationAction
    diagnostics: tuple[str, ...] = ()


class MigrationPlan(StrictContract):
    source_root: Path
    target_root: Path
    items: tuple[MigrationItem, ...]
    manifest_hash: str
    version: int = _MIGRATION_VERSION


class MigrationReport(StrictContract):
    converted: int = Field(ge=0)
    preserved: int = Field(ge=0)
    skipped: int = Field(ge=0)
    conflicts: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()


def plan_migration(source_root: Path, target_root: Path) -> MigrationPlan:
    source = source_root.resolve()
    target = target_root.resolve()
    items: list[MigrationItem] = []
    if not source.is_dir():
        return _make_plan(source, target, ())
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix.casefold() not in {".md", ".markdown", ".json"}:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.suffix.casefold() in {".md", ".markdown"}:
            items.append(
                MigrationItem(
                    source_path=path,
                    target_path=None,
                    source_hash=digest,
                    action=MigrationAction.PRESERVE_MARKDOWN,
                    diagnostics=("kept in read-only source root",),
                )
            )
            continue
        document_id = f"legacy-{digest[:24]}"
        items.append(
            MigrationItem(
                source_path=path,
                target_path=target / "pages" / document_id / "current.md",
                source_hash=digest,
                action=MigrationAction.CONVERT_JSON,
                diagnostics=("legacy metadata retained in frontmatter",),
            )
        )
    return _make_plan(source, target, tuple(items))


def apply_migration(plan: MigrationPlan) -> MigrationReport:
    if plan.version != _MIGRATION_VERSION or plan.manifest_hash != _plan_hash(plan.items):
        raise ValueError("migration plan is incompatible or has been modified")
    manifest_path = plan.target_root / "migration-manifest.json"
    manifest = _read_manifest(manifest_path)
    converted = preserved = skipped = 0
    conflicts: list[str] = []
    diagnostics: list[str] = []
    for item in plan.items:
        if not item.source_path.is_file():
            diagnostics.append(f"missing source: {item.source_path}")
            continue
        actual = hashlib.sha256(item.source_path.read_bytes()).hexdigest()
        if actual != item.source_hash:
            conflicts.append(f"source changed after planning: {item.source_path}")
            continue
        if item.action is MigrationAction.PRESERVE_MARKDOWN:
            preserved += 1
            continue
        assert item.target_path is not None
        rendered = _render_legacy_json(item)
        if item.target_path.exists():
            if item.target_path.read_text(encoding="utf-8") == rendered:
                skipped += 1
            else:
                conflicts.append(f"target exists with different content: {item.target_path}")
            continue
        _atomic_write(item.target_path, rendered)
        converted += 1
        manifest["applied"][item.source_hash] = item.target_path.relative_to(
            plan.target_root
        ).as_posix()
        _atomic_write(
            manifest_path,
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )
    return MigrationReport(
        converted=converted,
        preserved=preserved,
        skipped=skipped,
        conflicts=tuple(conflicts),
        diagnostics=tuple(diagnostics),
    )


def _make_plan(source: Path, target: Path, items: tuple[MigrationItem, ...]) -> MigrationPlan:
    return MigrationPlan(
        source_root=source,
        target_root=target,
        items=items,
        manifest_hash=_plan_hash(items),
    )


def _plan_hash(items: tuple[MigrationItem, ...]) -> str:
    payload = [item.model_dump(mode="json") for item in items]
    canonical = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _render_legacy_json(item: MigrationItem) -> str:
    payload = json.loads(item.source_path.read_text(encoding="utf-8"))
    title = (
        str(payload.get("title", item.source_path.stem))
        if isinstance(payload, dict)
        else item.source_path.stem
    )
    body = f"# {title}\n\n{_json_text(payload)}\n"
    document_id = f"legacy-{item.source_hash[:24]}"
    page = MarkdownKnowledgePage(
        document_id=document_id,
        metadata={
            "document_id": document_id,
            "title": title,
            "origin": "imported",
            "legacy_source": item.source_path.as_posix(),
            "source_hash": item.source_hash,
            "evidence_status": "needs_review",
            "execution_parameters_approved": False,
        },
        body=body,
        body_hash=hashlib.sha256(body.encode()).hexdigest(),
        path=item.target_path or item.source_path,
    )
    return render_markdown(page)


def _json_text(value: object) -> str:
    if isinstance(value, dict):
        return "\n".join(
            f"## {key}\n\n{_json_text(item)}" for key, item in sorted(value.items())
        )
    if isinstance(value, list):
        return "\n".join(f"- {_json_text(item)}" for item in value)
    return str(value)


def _read_manifest(path: Path) -> _MigrationManifest:
    if not path.exists():
        return {"version": _MIGRATION_VERSION, "applied": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("version") != _MIGRATION_VERSION:
        raise ValueError("incompatible migration manifest; use read-only recovery")
    applied = payload.get("applied")
    if not isinstance(applied, dict):
        raise ValueError("invalid migration manifest; use read-only recovery")
    return cast("_MigrationManifest", payload)


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(content, encoding="utf-8", newline="\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
