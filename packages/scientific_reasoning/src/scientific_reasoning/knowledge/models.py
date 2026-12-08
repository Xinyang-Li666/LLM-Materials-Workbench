"""Strict contracts for versioned scientific knowledge."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated
from urllib.parse import urlsplit

from pydantic import AwareDatetime, Field, model_validator

from ..models import AccessScope, NonEmptyStr, Sha256Hex, StrictContract


class KnowledgeSourceKind(StrEnum):
    RESEARCH_PAPER = "research_paper"
    THESIS = "thesis"
    SOFTWARE_MANUAL = "software_manual"
    BOOK_CHAPTER = "book_chapter"
    USER_NOTE = "user_note"
    WEB_EVIDENCE = "web_evidence"
    SIMULATION_ARTIFACT = "simulation_artifact"


class EvidenceGrade(StrEnum):
    A = "A"
    B = "B"
    C = "C"
    D = "D"


class KnowledgeOrigin(StrEnum):
    IMPORTED = "imported"
    GENERATED = "generated"
    USER_EDITED = "user_edited"


class EvidenceReviewStatus(StrEnum):
    VERIFIED = "verified"
    NEEDS_REVIEW = "needs_review"


class KnowledgeDocumentRevision(StrictContract):
    document_id: NonEmptyStr
    revision: NonEmptyStr
    body_hash: Sha256Hex
    source_ids: tuple[NonEmptyStr, ...]
    source_hashes: tuple[Sha256Hex, ...]
    evidence_bindings: tuple[NonEmptyStr, ...] = ()
    origin: KnowledgeOrigin
    parent_revision: NonEmptyStr | None = None
    evidence_status: EvidenceReviewStatus = EvidenceReviewStatus.VERIFIED
    execution_parameters_approved: bool = False
    updated_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))


class ExtractionIdentity(StrictContract):
    source_revision_key: Sha256Hex
    selected_chunk_hashes: tuple[Sha256Hex, ...]
    query: NonEmptyStr
    topic_scope: tuple[NonEmptyStr, ...]
    kind: KnowledgeSourceKind
    schema_version: NonEmptyStr
    prompt_version: NonEmptyStr
    model_policy_version: NonEmptyStr
    permission_scope: NonEmptyStr
    extraction_key: Sha256Hex

    @model_validator(mode="after")
    def verify_extraction_key(self) -> ExtractionIdentity:
        payload = self.model_dump(mode="json", exclude={"extraction_key"})
        canonical = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        )
        expected = hashlib.sha256(canonical.encode()).hexdigest()
        if self.extraction_key != expected:
            raise ValueError("extraction_key does not match extraction identity")
        return self

    @classmethod
    def create(cls, **values: object) -> ExtractionIdentity:
        canonical = json.dumps(
            values, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        )
        return cls.model_validate(
            {**values, "extraction_key": hashlib.sha256(canonical.encode()).hexdigest()}
        )


class IngestState(StrEnum):
    PARSED = "parsed"
    INDEXED = "indexed"
    EXTRACTED = "extracted"
    VALIDATED = "validated"
    COMMITTED = "committed"
    FAILED = "failed"
    OCR_REQUIRED = "ocr_required"


class KnowledgeSource(StrictContract):
    source_id: NonEmptyStr
    logical_source_id: NonEmptyStr
    kind: KnowledgeSourceKind
    title: NonEmptyStr
    content_hash: Sha256Hex
    evidence_grade: EvidenceGrade
    access_scope: AccessScope
    allow_external_processing: bool
    url: NonEmptyStr | None = None
    accessed_at: AwareDatetime | None = None
    software: NonEmptyStr | None = None
    software_version: NonEmptyStr | None = None

    @model_validator(mode="after")
    def require_kind_metadata(self) -> KnowledgeSource:
        if self.kind is KnowledgeSourceKind.WEB_EVIDENCE:
            if self.url is None or self.accessed_at is None:
                raise ValueError("web evidence requires URL and access time")
            parsed = urlsplit(self.url)
            if parsed.scheme != "https" or not parsed.netloc:
                raise ValueError("web evidence URL must use HTTPS")
        if self.kind is KnowledgeSourceKind.SOFTWARE_MANUAL and (
            self.software is None or self.software_version is None
        ):
            raise ValueError("software manual requires software and version")
        return self


class KnowledgeChunk(StrictContract):
    chunk_id: NonEmptyStr
    source_id: NonEmptyStr
    page_number: int | None = Field(default=None, ge=1)
    section_path: tuple[NonEmptyStr, ...] = ()
    text: NonEmptyStr
    text_hash: Sha256Hex
    character_start: int = Field(ge=0)
    character_end: int = Field(gt=0)
    backlinks: tuple[NonEmptyStr, ...] = ()
    forward_links: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def require_location_and_range(self) -> KnowledgeChunk:
        if self.page_number is None and not self.section_path:
            raise ValueError("knowledge chunk requires page or section location")
        if self.character_end <= self.character_start:
            raise ValueError("character end must be greater than start")
        for links in (self.backlinks, self.forward_links):
            if len(links) != len(set(links)):
                raise ValueError("knowledge chunk links must be unique")
            if self.chunk_id in links:
                raise ValueError("knowledge chunk cannot link to itself")
        return self


_SUCCESS_PATH = (
    IngestState.PARSED,
    IngestState.INDEXED,
    IngestState.EXTRACTED,
    IngestState.VALIDATED,
    IngestState.COMMITTED,
)


class IngestRecord(StrictContract):
    ingest_id: NonEmptyStr
    source_id: NonEmptyStr
    state: IngestState
    state_history: Annotated[tuple[IngestState, ...], Field(min_length=1)]
    failure_code: NonEmptyStr | None = None

    @model_validator(mode="after")
    def require_valid_transition_history(self) -> IngestRecord:
        if self.state_history[-1] is not self.state:
            raise ValueError("final ingest state must match state history")
        if self.state in {IngestState.FAILED, IngestState.OCR_REQUIRED}:
            prefix = self.state_history[:-1]
            if prefix != _SUCCESS_PATH[: len(prefix)]:
                raise ValueError("invalid ingest state transition")
            return self
        if self.state_history != _SUCCESS_PATH[: len(self.state_history)]:
            raise ValueError("invalid ingest state transition")
        return self
