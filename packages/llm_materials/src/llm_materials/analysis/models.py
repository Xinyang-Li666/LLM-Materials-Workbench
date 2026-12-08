"""Immutable contracts shared by deterministic scientific analyzers."""

from __future__ import annotations

import math
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal, Self

from pydantic import AwareDatetime, Field, JsonValue, field_validator, model_validator

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from ..recipes.base import PropertyKind
from ..workflow.approval import content_hash


class GateStatus(StrEnum):
    PASSED = "passed"
    WARNING = "warning"
    INCONCLUSIVE = "inconclusive"
    FAILED = "failed"


class TerminalStatus(StrEnum):
    VERIFIED_RESULT = "VERIFIED_RESULT"
    PROVISIONAL_RESULT = "PROVISIONAL_RESULT"
    INCONCLUSIVE = "INCONCLUSIVE"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    USER_DECISION_REQUIRED = "USER_DECISION_REQUIRED"
    FAILED_WITH_DIAGNOSIS = "FAILED_WITH_DIAGNOSIS"


class ClaimLevel(StrEnum):
    VERIFIED = "verified"
    PROVISIONAL = "provisional"
    DIAGNOSTIC = "diagnostic"
    HYPOTHESIS = "hypothesis"


class UnitSystem(StrictContract):
    time: Literal["fs", "ps", "ns"]
    length: Literal["angstrom", "nm", "m"]
    energy: Literal["eV", "J"]
    pressure: Literal["bar", "GPa", "Pa"]
    volume: Literal["angstrom^3", "nm^3", "m^3"]


class VolumeDefinition(StrictContract):
    method: Literal["cell_determinant", "thermo_volume", "constant"]
    source_ref: NonEmptyStr

    @model_validator(mode="after")
    def explain_volume_definition(self) -> VolumeDefinition:
        if not self.source_ref.startswith(("artifact://", "parameter://")):
            raise ValueError("volume definition needs an artifact:// or parameter:// source")
        return self


class AnalysisRequest(StrictContract):
    analysis_id: NonEmptyStr
    study_id: NonEmptyStr
    property_kind: PropertyKind
    run_refs: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    artifact_refs: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    artifact_hashes: dict[NonEmptyStr, Sha256Hex]
    recipe_ref: NonEmptyStr
    parameters: dict[NonEmptyStr, JsonValue]
    unit_system: UnitSystem
    volume_definition: VolumeDefinition
    output_root: NonEmptyStr

    @field_validator("run_refs", "artifact_refs")
    @classmethod
    def require_unique_refs(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("analysis references must be unique")
        return values

    @field_validator("output_root")
    @classmethod
    def require_relative_output(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or "\\" in value:
            raise ValueError("analysis output_root must be a relative POSIX path")
        return value

    @model_validator(mode="after")
    def bind_artifact_hashes(self) -> AnalysisRequest:
        if set(self.artifact_refs) != set(self.artifact_hashes):
            raise ValueError("artifact hash keys must exactly match artifact_refs")
        _reject_nonfinite(self.parameters, "analysis parameters")
        return self


class QualityGateResult(StrictContract):
    gate_id: NonEmptyStr
    gate_name: NonEmptyStr
    status: GateStatus
    metrics: dict[NonEmptyStr, JsonValue]
    thresholds: dict[NonEmptyStr, JsonValue]
    evidence_refs: tuple[NonEmptyStr, ...]
    failure_codes: tuple[NonEmptyStr, ...]
    recommended_terminal_status: TerminalStatus | None = None

    @field_validator("failure_codes")
    @classmethod
    def require_unique_failure_codes(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("quality gate failure codes must be unique")
        return values

    @model_validator(mode="after")
    def validate_status(self) -> QualityGateResult:
        if self.status is GateStatus.PASSED and self.failure_codes:
            raise ValueError("a passed quality gate cannot contain failure codes")
        if self.status in {GateStatus.INCONCLUSIVE, GateStatus.FAILED} and not self.failure_codes:
            raise ValueError("an unsuccessful quality gate needs failure codes")
        return self


class ScientificClaim(StrictContract):
    claim_id: NonEmptyStr
    claim_type: NonEmptyStr
    level: ClaimLevel
    statement: NonEmptyStr
    value: JsonValue
    unit: NonEmptyStr | None
    uncertainty: Annotated[float, Field(ge=0)] | None
    conditions: dict[NonEmptyStr, JsonValue]
    evidence_refs: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    limitations: tuple[NonEmptyStr, ...]

    @model_validator(mode="after")
    def validate_quantitative_claim(self) -> ScientificClaim:
        _reject_nonfinite(self.value, "claim value")
        _reject_nonfinite(self.conditions, "claim conditions")
        if self.uncertainty is not None and not math.isfinite(self.uncertainty):
            raise ValueError("claim uncertainty must be finite")
        if self.level in {ClaimLevel.VERIFIED, ClaimLevel.PROVISIONAL} and self.unit is None:
            raise ValueError("quantitative result claims require a unit")
        return self


class AnalysisRecord(StrictContract):
    analysis_id: NonEmptyStr
    analyzer_version: NonEmptyStr
    input_hashes: Annotated[dict[NonEmptyStr, Sha256Hex], Field(min_length=1)]
    parameters: dict[NonEmptyStr, JsonValue]
    statistics: dict[NonEmptyStr, JsonValue]
    quality_gates: Annotated[tuple[QualityGateResult, ...], Field(min_length=1)]
    claims: tuple[ScientificClaim, ...]
    terminal_status: TerminalStatus
    artifact_refs: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    started_at: AwareDatetime
    completed_at: AwareDatetime
    content_hash: Sha256Hex

    @model_validator(mode="after")
    def validate_record(self) -> AnalysisRecord:
        if self.completed_at < self.started_at:
            raise ValueError("completed_at must not precede started_at")
        if self.terminal_status is TerminalStatus.VERIFIED_RESULT:
            if any(gate.status is not GateStatus.PASSED for gate in self.quality_gates):
                raise ValueError("verified result requires every quality gate to pass")
            if not any(claim.level is ClaimLevel.VERIFIED for claim in self.claims):
                raise ValueError("verified result requires a verified claim")
        elif any(claim.level is ClaimLevel.VERIFIED for claim in self.claims):
            raise ValueError("verified claim is incompatible with the terminal status")
        _reject_nonfinite(self.parameters, "analysis parameters")
        _reject_nonfinite(self.statistics, "analysis statistics")
        expected = content_hash(self, ignored_fields={"content_hash"})
        if self.content_hash != expected:
            raise ValueError("content_hash does not match analysis record")
        return self

    @classmethod
    def create(cls, **data: Any) -> Self:
        unhashed = dict(data)
        raw_gates = unhashed.get("quality_gates", ())
        unhashed["quality_gates"] = tuple(
            item
            if isinstance(item, QualityGateResult)
            else QualityGateResult.model_validate(item)
            for item in raw_gates
        )
        raw_claims = unhashed.get("claims", ())
        unhashed["claims"] = tuple(
            item if isinstance(item, ScientificClaim) else ScientificClaim.model_validate(item)
            for item in raw_claims
        )
        normalized = cls.model_construct(
            **unhashed, content_hash="0" * 64
        ).model_dump(mode="json", exclude={"content_hash"})
        return cls.model_validate({**unhashed, "content_hash": content_hash(normalized)})


def _reject_nonfinite(value: JsonValue, label: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{label} must not contain non-finite values")
    if isinstance(value, list):
        for item in value:
            _reject_nonfinite(item, label)
    elif isinstance(value, dict):
        for item in value.values():
            _reject_nonfinite(item, label)
