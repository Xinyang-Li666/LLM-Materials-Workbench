"""Registration of local source files without public path disclosure."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from enum import StrEnum
from hashlib import sha256
from pathlib import Path

from pydantic import AwareDatetime, Field, model_validator

from ..models import AccessScope, NonEmptyStr, Sha256Hex, StrictContract
from .assets import LocalKnowledgeLayout
from .models import EvidenceGrade, KnowledgeSourceKind


class SourceStorageMode(StrEnum):
    MANAGED_COPY = "managed_copy"
    EXTERNAL_REFERENCE = "external_reference"


class RedistributionStatus(StrEnum):
    OPEN = "open"
    LOCAL_ONLY = "local_only"
    USER_SUPPLIED = "user_supplied"


class SourceDiscoveryStatus(StrEnum):
    METADATA_REQUIRED = "metadata_required"


class UnregisteredSourceCandidate(StrictContract):
    relative_path: NonEmptyStr
    extension: NonEmptyStr
    size_bytes: int = Field(ge=0)
    content_hash: Sha256Hex
    status: SourceDiscoveryStatus = SourceDiscoveryStatus.METADATA_REQUIRED


class SourceDiscoveryReport(StrictContract):
    candidates: tuple[UnregisteredSourceCandidate, ...]
    diagnostics: tuple[NonEmptyStr, ...] = ()


class SourceAssetMetadata(StrictContract):
    source_id: NonEmptyStr
    kind: KnowledgeSourceKind
    title: NonEmptyStr
    content_hash: Sha256Hex
    evidence_grade: EvidenceGrade = EvidenceGrade.B
    access_scope: AccessScope
    redistribution_status: RedistributionStatus
    license_id: NonEmptyStr | None = None
    software: NonEmptyStr | None = None
    software_version: NonEmptyStr | None = None
    url: NonEmptyStr | None = None
    accessed_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def validate_identity(self) -> SourceAssetMetadata:
        if re.fullmatch(r"[a-z0-9][a-z0-9._-]{1,127}", self.source_id) is None:
            raise ValueError("invalid source_id")
        if self.kind is KnowledgeSourceKind.SOFTWARE_MANUAL and (
            self.software is None or self.software_version is None
        ):
            raise ValueError("software manual requires software and version")
        if self.kind is KnowledgeSourceKind.WEB_EVIDENCE and (
            self.url is None or self.accessed_at is None
        ):
            raise ValueError("web evidence requires URL and access time")
        return self


class PublicSourceAssetRecord(StrictContract):
    metadata: SourceAssetMetadata
    storage_mode: SourceStorageMode
    public_locator: NonEmptyStr


class SourceAssetRecord(PublicSourceAssetRecord):
    asset_path: Path
    metadata_path: Path

    def public_record(self) -> PublicSourceAssetRecord:
        return PublicSourceAssetRecord(
            metadata=self.metadata,
            storage_mode=self.storage_mode,
            public_locator=self.public_locator,
        )


class SourceRegistryError(RuntimeError):
    pass


class SourceRegistry:
    def __init__(self, layout: LocalKnowledgeLayout) -> None:
        self.layout = layout

    def register(
        self,
        path: Path,
        metadata: SourceAssetMetadata,
        mode: SourceStorageMode,
    ) -> SourceAssetRecord:
        source = path.resolve(strict=False)
        try:
            actual_hash = sha256(source.read_bytes()).hexdigest()
        except OSError as exc:
            raise SourceRegistryError("SOURCE_UNREADABLE") from exc
        if actual_hash != metadata.content_hash:
            raise SourceRegistryError("SOURCE_HASH_MISMATCH")
        self.layout.ensure()
        record_dir = self.layout.source_path(metadata.source_id, "record.json").parent
        record_path = record_dir / "record.json"
        if record_path.exists():
            existing = _read_record(record_path)
            if existing.metadata.content_hash != actual_hash:
                raise SourceRegistryError("SOURCE_ID_CONFLICT")
            return existing
        record_dir.mkdir(parents=True, exist_ok=True)
        asset_path = source
        if mode is SourceStorageMode.MANAGED_COPY:
            asset_path = record_dir / source.name
            _atomic_copy(source, asset_path)
        record = SourceAssetRecord(
            metadata=metadata,
            storage_mode=mode,
            public_locator=f"knowledge://source/{metadata.source_id}",
            asset_path=asset_path,
            metadata_path=record_path,
        )
        _atomic_json(record_path, record.model_dump(mode="json"))
        return record

    def discover_unregistered(self) -> SourceDiscoveryReport:
        """Audit local files that still need explicit source metadata."""
        root = self.layout.sources_root
        if not root.is_dir():
            return SourceDiscoveryReport(candidates=())
        resolved_root = root.resolve(strict=True)
        candidates: list[UnregisteredSourceCandidate] = []
        diagnostics: list[str] = []
        record_directories: set[Path] = set()
        registered_assets: set[Path] = set()
        for record_path in root.rglob("record.json"):
            record_directories.add(record_path.parent.resolve(strict=False))
            try:
                registered_assets.add(_read_record(record_path).asset_path.resolve(strict=False))
            except SourceRegistryError:
                relative_record = record_path.relative_to(root).as_posix()
                diagnostics.append(f"SOURCE_RECORD_INVALID:{relative_record}")
        paths = sorted(root.rglob("*"), key=lambda item: item.as_posix().casefold())
        for path in paths:
            relative = path.relative_to(root)
            relative_text = relative.as_posix()
            if _ignore_discovery_path(relative):
                continue
            if path.suffix.lower() not in _DISCOVERABLE_SUFFIXES:
                continue
            if any(
                directory == path.parent or directory in path.parents
                for directory in record_directories
            ):
                continue
            try:
                resolved = path.resolve(strict=True)
            except OSError:
                diagnostics.append(f"SOURCE_UNREADABLE:{relative_text}")
                continue
            if resolved != resolved_root and resolved_root not in resolved.parents:
                diagnostics.append(f"SOURCE_PATH_ESCAPE:{relative_text}")
                continue
            if resolved in registered_assets:
                continue
            if not resolved.is_file():
                continue
            try:
                before = resolved.stat()
                content = resolved.read_bytes()
                after = resolved.stat()
            except OSError:
                diagnostics.append(f"SOURCE_UNREADABLE:{relative_text}")
                continue
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                diagnostics.append(f"SOURCE_CHANGED_DURING_AUDIT:{relative_text}")
                continue
            candidates.append(
                UnregisteredSourceCandidate(
                    relative_path=relative_text,
                    extension=path.suffix.lower(),
                    size_bytes=after.st_size,
                    content_hash=sha256(content).hexdigest(),
                )
            )
        return SourceDiscoveryReport(
            candidates=tuple(candidates),
            diagnostics=tuple(diagnostics),
        )


def _read_record(path: Path) -> SourceAssetRecord:
    try:
        return SourceAssetRecord.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SourceRegistryError("SOURCE_RECORD_INVALID") from exc


_DISCOVERABLE_SUFFIXES = frozenset(
    {".pdf", ".md", ".markdown", ".html", ".htm", ".txt"}
)


def _ignore_discovery_path(path: Path) -> bool:
    if any(part.startswith(".") for part in path.parts):
        return True
    name = path.name.casefold()
    return name == "record.json" or name.startswith("~$") or name.endswith(("~", ".tmp", ".part"))


def _atomic_copy(source: Path, target: Path) -> None:
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: object) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, ensure_ascii=False, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
