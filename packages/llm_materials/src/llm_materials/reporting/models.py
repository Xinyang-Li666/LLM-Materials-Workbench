"""Evidence-linked report contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Self

from pydantic import Field, JsonValue, field_validator, model_validator

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from ..workflow.approval import content_hash


class ClaimCategory(StrEnum):
    OBSERVATION = "OBSERVATION"
    DERIVED = "DERIVED"
    SUPPORTED_INTERPRETATION = "SUPPORTED_INTERPRETATION"
    HYPOTHESIS = "HYPOTHESIS"
    RECOMMENDATION = "RECOMMENDATION"
    LIMITATION = "LIMITATION"


class ReproducibilityLevel(StrEnum):
    PRIVATE_AUDITABLE = "private_auditable"
    PUBLIC_METADATA = "public_metadata"
    PUBLIC_REPRODUCIBLE = "public_reproducible"


class ReportClaim(StrictContract):
    claim_id: NonEmptyStr
    category: ClaimCategory
    statement: NonEmptyStr
    value: JsonValue = None
    unit: NonEmptyStr | None = None
    uncertainty: Annotated[float, Field(ge=0)] | None = None
    conditions: dict[NonEmptyStr, JsonValue] = Field(default_factory=dict)
    structure_ref: NonEmptyStr | None = None
    dp_model_ref: NonEmptyStr | None = None
    analysis_id: NonEmptyStr | None = None
    evidence_refs: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    limitations: tuple[NonEmptyStr, ...]
    formal_conclusion: bool

    @model_validator(mode="after")
    def bind_formal_conclusion(self) -> ReportClaim:
        required = (
            self.value is not None,
            self.unit is not None,
            self.uncertainty is not None,
            bool(self.conditions),
            self.structure_ref is not None,
            self.dp_model_ref is not None,
            self.analysis_id is not None,
        )
        if self.formal_conclusion and not all(required):
            raise ValueError(
                "formal conclusion requires value, unit, uncertainty, conditions, "
                "structure, DP model, and analysis ID"
            )
        return self


class ReportManifest(StrictContract):
    report_id: NonEmptyStr
    project_id: NonEmptyStr
    research_contract_hash: Sha256Hex
    analysis_ids: tuple[NonEmptyStr, ...]
    decision_ids: tuple[NonEmptyStr, ...]
    claim_ids: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    artifact_refs: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    reproducibility_level: ReproducibilityLevel
    content_hash: Sha256Hex

    @field_validator("analysis_ids", "decision_ids", "claim_ids", "artifact_refs")
    @classmethod
    def require_unique_refs(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("report manifest references must be unique")
        return values

    @model_validator(mode="after")
    def validate_hash(self) -> ReportManifest:
        expected = content_hash(self, ignored_fields={"content_hash"})
        if self.content_hash != expected:
            raise ValueError("content_hash does not match report manifest")
        return self

    @classmethod
    def create(cls, **data: Any) -> Self:
        normalized = cls.model_construct(
            **data, content_hash="0" * 64
        ).model_dump(mode="json", exclude={"content_hash"})
        return cls.model_validate({**data, "content_hash": content_hash(normalized)})


class ReportPackage(StrictContract):
    manifest: ReportManifest
    claims: Annotated[tuple[ReportClaim, ...], Field(min_length=1)]
    markdown: NonEmptyStr
