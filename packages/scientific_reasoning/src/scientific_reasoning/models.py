"""Strict evidence, license, and knowledge-scope contracts."""

from __future__ import annotations

from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class StrictContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class SourceType(StrEnum):
    USER_DOCUMENT = "user_document"
    OFFICIAL_MANUAL = "official_manual"
    OPEN_DATA = "open_data"
    OPEN_METADATA = "open_metadata"
    PUBLISHED_PAPER = "published_paper"
    BOOK = "book"
    LOCAL_KNOWLEDGE = "local_knowledge"
    KNOWLEDGE_CONCEPT = "knowledge_concept"
    KNOWLEDGE_METHOD = "knowledge_method"
    KNOWLEDGE_LITERATURE = "knowledge_literature"


class ContentKind(StrEnum):
    METADATA = "metadata"
    EXCERPT = "excerpt"
    FULL_TEXT = "full_text"
    DATA = "data"


class AcquisitionMethod(StrEnum):
    USER_PROVIDED = "user_provided"
    AUTO_METADATA = "auto_metadata"
    AUTO_OPEN_ACCESS = "auto_open_access"
    LOCAL_INDEXED = "local_indexed"


class AccessScope(StrEnum):
    LOCAL_PRIVATE = "local_private"
    PROJECT_PRIVATE = "project_private"
    PUBLIC = "public"


class RedistributionPolicy(StrEnum):
    PROHIBITED = "prohibited"
    UNKNOWN = "unknown"
    ALLOWED_WITH_ATTRIBUTION = "allowed_with_attribution"
    ALLOWED = "allowed"


class PublicationScope(StrEnum):
    PRIVATE_RESEARCH = "private_research"
    PUBLIC_RELEASE = "public_release"


class EvidenceUse(StrEnum):
    LOCAL_REASONING = "local_reasoning"
    EXTERNAL_LLM = "external_llm"
    PUBLICATION = "publication"


class PermissionLevel(StrEnum):
    L0 = "L0"
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"


class EvidenceLicense(StrictContract):
    identifier: NonEmptyStr
    redistribution: RedistributionPolicy


class EvidenceRef(StrictContract):
    evidence_id: NonEmptyStr
    project_id: NonEmptyStr | None
    source_type: SourceType
    title: NonEmptyStr
    locator: NonEmptyStr
    content_hash: Sha256Hex
    license: EvidenceLicense
    access_scope: AccessScope
    content_kind: ContentKind
    acquisition_method: AcquisitionMethod
    allow_external_processing: bool
    excerpt_ref: NonEmptyStr | None
    retrieved_at: AwareDatetime

    @field_validator("locator")
    @classmethod
    def require_traceable_locator(cls, value: str) -> str:
        if not value.startswith(("artifact://", "https://", "knowledge://")):
            raise ValueError("evidence locator must be an artifact, HTTPS, or knowledge reference")
        return value

    @model_validator(mode="after")
    def enforce_acquisition_and_distribution_boundaries(self) -> EvidenceRef:
        if self.access_scope is AccessScope.PROJECT_PRIVATE and self.project_id is None:
            raise ValueError("project-private evidence requires project_id")
        if self.source_type is SourceType.USER_DOCUMENT:
            if self.acquisition_method is not AcquisitionMethod.USER_PROVIDED:
                raise ValueError("user documents must be acquired through the user interface")
            if self.access_scope is AccessScope.PUBLIC:
                raise ValueError("user documents cannot be public evidence by default")
        if (
            self.content_kind is ContentKind.FULL_TEXT
            and self.acquisition_method is AcquisitionMethod.AUTO_METADATA
        ):
            raise ValueError("automatic full-text acquisition requires open access")
        if (
            self.acquisition_method is AcquisitionMethod.AUTO_METADATA
            and self.content_kind is not ContentKind.METADATA
        ):
            raise ValueError("automatic metadata acquisition cannot contain full text")
        if self.acquisition_method is AcquisitionMethod.AUTO_OPEN_ACCESS:
            if self.access_scope is not AccessScope.PUBLIC:
                raise ValueError("automatically acquired open content must be public")
            if self.license.redistribution in {
                RedistributionPolicy.PROHIBITED,
                RedistributionPolicy.UNKNOWN,
            }:
                raise ValueError("open content requires redistribution permission")
        if (
            self.access_scope is AccessScope.PUBLIC
            and self.content_kind is ContentKind.FULL_TEXT
            and self.license.redistribution
            in {
                RedistributionPolicy.PROHIBITED,
                RedistributionPolicy.UNKNOWN,
            }
        ):
            raise ValueError("public full text requires redistribution permission")
        if (
            self.source_type is SourceType.OPEN_METADATA
            and self.content_kind is not ContentKind.METADATA
        ):
            raise ValueError("open metadata evidence must contain metadata only")
        return self


class KnowledgeScope(StrictContract):
    project_id: NonEmptyStr
    topic_paths: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    allowed_source_types: Annotated[tuple[SourceType, ...], Field(min_length=1)]
    allow_external_llm: bool
    allow_full_text_external: bool
    publication_scope: PublicationScope

    @field_validator("topic_paths")
    @classmethod
    def require_relative_topic_paths(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        for value in values:
            path = PurePosixPath(value)
            if path.is_absolute() or ".." in path.parts or "\\" in value:
                raise ValueError("topic paths must be relative POSIX paths")
        if len(values) != len(set(values)):
            raise ValueError("topic paths must be unique")
        return values

    @field_validator("allowed_source_types")
    @classmethod
    def require_unique_source_types(cls, values: tuple[SourceType, ...]) -> tuple[SourceType, ...]:
        if len(values) != len(set(values)):
            raise ValueError("allowed source types must be unique")
        return values

    @model_validator(mode="after")
    def full_text_requires_external_permission(self) -> KnowledgeScope:
        if self.allow_full_text_external and not self.allow_external_llm:
            raise ValueError("full-text external access requires external LLM permission")
        return self


class EvidenceAuthorization(StrictContract):
    evidence_id: NonEmptyStr
    use: EvidenceUse
    allowed: bool
    failure_codes: tuple[NonEmptyStr, ...]

    @model_validator(mode="after")
    def require_consistent_decision(self) -> EvidenceAuthorization:
        if self.allowed == bool(self.failure_codes):
            raise ValueError("authorization decision and failure codes are inconsistent")
        if len(self.failure_codes) != len(set(self.failure_codes)):
            raise ValueError("authorization failure codes must be unique")
        return self


class ReasoningBudget(StrictContract):
    max_search_hits: int = Field(gt=0)
    max_tool_calls: int = Field(gt=0)
    max_model_tokens: int = Field(gt=0)


class ReasoningRequest(StrictContract):
    request_id: NonEmptyStr
    research_contract_ref: NonEmptyStr
    analysis_refs: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    question: NonEmptyStr
    knowledge_scope: KnowledgeScope
    permission_level: PermissionLevel
    budget: ReasoningBudget

    @field_validator("analysis_refs")
    @classmethod
    def require_unique_analysis_refs(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("analysis references must be unique")
        return values


class EvidenceStatement(StrictContract):
    statement: NonEmptyStr
    evidence_ids: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]

    @field_validator("evidence_ids")
    @classmethod
    def require_unique_evidence_ids(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("statement evidence references must be unique")
        return values


class KnowledgeGap(StrictContract):
    code: NonEmptyStr
    description: NonEmptyStr


class ToolError(StrictContract):
    operation: NonEmptyStr
    code: NonEmptyStr
    message: NonEmptyStr
    retryable: bool


class ReasoningResult(StrictContract):
    result_id: NonEmptyStr
    observations: tuple[EvidenceStatement, ...] = ()
    supported_interpretations: tuple[EvidenceStatement, ...] = ()
    hypotheses: tuple[EvidenceStatement, ...] = ()
    conflicts: tuple[EvidenceStatement, ...] = ()
    knowledge_gaps: tuple[KnowledgeGap, ...] = ()
    evidence_refs: tuple[EvidenceRef, ...] = ()
    model_records: tuple[dict[str, str | int | float | bool | None], ...] = ()
    tool_errors: tuple[ToolError, ...] = ()

    @model_validator(mode="after")
    def require_bound_and_unique_evidence(self) -> ReasoningResult:
        evidence_ids = tuple(item.evidence_id for item in self.evidence_refs)
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("reasoning evidence references must be unique")
        known = set(evidence_ids)
        statements = (
            *self.observations,
            *self.supported_interpretations,
            *self.hypotheses,
            *self.conflicts,
        )
        for statement in statements:
            if not set(statement.evidence_ids) <= known:
                raise ValueError("reasoning statements must reference bound evidence")
        return self
