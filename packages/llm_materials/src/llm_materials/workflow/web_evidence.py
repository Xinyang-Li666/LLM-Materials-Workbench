"""Versioned Codex web evidence and evidence-grade gates."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path

from pydantic import AwareDatetime, model_validator
from scientific_reasoning.knowledge.models import (
    EvidenceGrade as KnowledgeEvidenceGrade,
)
from scientific_reasoning.knowledge.models import (
    KnowledgeSource,
    KnowledgeSourceKind,
)
from scientific_reasoning.models import AccessScope

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.storage.layout import StorageLayout


class EvidenceGrade(StrEnum):
    A = "A"
    B = "B"
    C = "C"
    D = "D"


class EvidenceOrigin(StrEnum):
    WEB_RETRIEVAL = "web_retrieval"
    MODEL_PRIOR = "model_prior"


class WebEvidencePacket(StrictContract):
    evidence_id: NonEmptyStr
    origin: EvidenceOrigin
    url: NonEmptyStr | None
    title: NonEmptyStr
    accessed_at: AwareDatetime
    summary: NonEmptyStr
    minimal_excerpt: NonEmptyStr
    content_hash: Sha256Hex
    grade: EvidenceGrade
    retrieval_purpose: NonEmptyStr

    @model_validator(mode="after")
    def require_origin_boundaries(self) -> WebEvidencePacket:
        if self.origin is EvidenceOrigin.WEB_RETRIEVAL and (
            self.url is None or not self.url.startswith("https://")
        ):
            raise ValueError("web retrieval evidence requires an HTTPS URL")
        if self.origin is EvidenceOrigin.MODEL_PRIOR:
            if self.url is not None:
                raise ValueError("model prior cannot claim a retrieved URL")
            if self.grade is not EvidenceGrade.D:
                raise ValueError("model prior without URL must remain grade D")
        return self


class StoredWebEvidence(StrictContract):
    packet: WebEvidencePacket
    version: int
    path: Path


class WebEvidenceStore:
    def __init__(
        self,
        layout: StorageLayout,
        *,
        replacer: Callable[[Path, Path], None] = os.replace,
    ) -> None:
        self._layout = layout
        self._replace = replacer

    def add(self, project_id: str, packet: WebEvidencePacket) -> StoredWebEvidence:
        identity = packet.url or f"model-prior:{packet.evidence_id}"
        directory = (
            self._layout.project_dir(project_id)
            / "web-evidence"
            / hashlib.sha256(identity.encode()).hexdigest()
        )
        for path in sorted(directory.glob("v*.json")) if directory.exists() else ():
            existing = WebEvidencePacket.model_validate_json(path.read_text(encoding="utf-8"))
            if existing.content_hash == packet.content_hash:
                return StoredWebEvidence(
                    packet=existing,
                    version=int(path.stem.removeprefix("v")),
                    path=path,
                )
        versions = [
            int(path.stem.removeprefix("v"))
            for path in directory.glob("v*.json")
            if path.stem.removeprefix("v").isdigit()
        ] if directory.exists() else []
        version = max(versions, default=0) + 1
        path = directory / f"v{version:04d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text(
                packet.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            self._replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return StoredWebEvidence(packet=packet, version=version, path=path)


def can_support_formal_conclusion(packets: tuple[WebEvidencePacket, ...]) -> bool:
    return any(
        packet.origin is EvidenceOrigin.WEB_RETRIEVAL
        and packet.url is not None
        and packet.grade is not EvidenceGrade.D
        for packet in packets
    )


def to_knowledge_source(packet: WebEvidencePacket) -> KnowledgeSource:
    if packet.origin is not EvidenceOrigin.WEB_RETRIEVAL or packet.url is None:
        raise ValueError("only retrieved web evidence can enter the web knowledge source")
    return KnowledgeSource(
        source_id=packet.evidence_id,
        logical_source_id=packet.url or f"model-prior:{packet.evidence_id}",
        kind=KnowledgeSourceKind.WEB_EVIDENCE,
        title=packet.title,
        content_hash=packet.content_hash,
        evidence_grade=KnowledgeEvidenceGrade(packet.grade.value),
        access_scope=AccessScope.PUBLIC,
        allow_external_processing=True,
        url=packet.url,
        accessed_at=packet.accessed_at,
    )
