"""Strict contracts for the R2SCAN candidate-library campaign."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract

ELEMENT_ORDER = (
    "Ti",
    "Zr",
    "Hf",
    "V",
    "Nb",
    "Ta",
    "Cr",
    "Mo",
    "W",
    "B",
    "C",
    "N",
    "O",
)


class R2ScanChannel(StrEnum):
    MP_STATIC = "mp_static"
    GAP20_CARBON = "gap20_carbon"
    OXIDE_DPA31 = "oxide_dpa31"
    CARBIDE_HEMC = "carbide_hemc"
    SOLID_SOLUTION = "solid_solution"
    REACTION_64ATOM = "reaction_64atom"


FINAL_QUOTAS = {
    R2ScanChannel.MP_STATIC: 2_000,
    R2ScanChannel.GAP20_CARBON: 500,
    R2ScanChannel.OXIDE_DPA31: 1_500,
    R2ScanChannel.CARBIDE_HEMC: 1_000,
    R2ScanChannel.SOLID_SOLUTION: 2_500,
    R2ScanChannel.REACTION_64ATOM: 2_500,
}


class R2ScanStage(StrEnum):
    AUDIT_COMPLETE = "audit_complete"
    STRUCTURE_CAPABILITY_REVIEW = "structure_capability_review"
    # Compatibility for campaign state written before the LLM-MatGen route correction.
    STRUCTURE_FUNCTIONS_REVIEW = "structure_functions_review"
    STRUCTURE_GENERATION = "structure_generation"
    STRUCTURE_GATE = "structure_gate"
    HEMC_SMOKE_REVIEW = "hemc_smoke_review"
    HEMC_SMOKE = "hemc_smoke"
    DPA_FUNCTION_REQUIRED = "dpa_function_required"
    DPA_ENVIRONMENT_REVIEW = "dpa_environment_review"
    DPA_SMOKE_REVIEW = "dpa_smoke_review"
    DPA_SMOKE = "dpa_smoke"
    MD_MATRIX_REVIEW = "md_matrix_review"
    MD_PILOT_REVIEW = "md_pilot_review"
    MD_PILOT = "md_pilot"
    MD_10_PERCENT_REVIEW = "md_10_percent_review"
    MD_10_PERCENT = "md_10_percent"
    MD_90_PERCENT_REVIEW = "md_90_percent_review"
    MD_90_PERCENT = "md_90_percent"
    FILTER_AND_SELECT = "filter_and_select"
    DELIVERY_AUDIT = "delivery_audit"
    CANDIDATE_LIBRARY_COMPLETED = "candidate_library_completed"


class GateDecision(StrEnum):
    PASS = "pass"
    HUMAN_REVIEW = "human_review"
    FAIL = "fail"


_LOGICAL_REF = re.compile(r"^(?:artifact|env|private|profile)://[A-Za-z0-9][A-Za-z0-9._/-]*$")
_SAFE_TOKEN = re.compile(r"^[^;&|\r\n\0]+$")


def _json_ready(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _json_ready(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_ready(item) for item in value]
    if isinstance(value, StrEnum):
        return value.value
    return value


def manifest_content_hash(payload: Mapping[str, object]) -> str:
    """Return the canonical hash for immutable manifest content."""
    content = {
        str(key): value
        for key, value in payload.items()
        if key not in {"content_hash", "gate_decision"}
    }
    encoded = json.dumps(
        _json_ready(content),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _unique(values: tuple[str, ...], field_name: str) -> tuple[str, ...]:
    if len(values) != len(set(values)):
        raise ValueError(f"{field_name} must not contain duplicates")
    return values


def _logical_ref(value: str, field_name: str) -> str:
    if not _LOGICAL_REF.fullmatch(value):
        raise ValueError(f"{field_name} must be a logical private reference")
    return value


def _relative_posix(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError("paths must be relative normalized POSIX paths")
    return value


class RegisteredInput(StrictContract):
    role: NonEmptyStr
    size_bytes: Annotated[int, Field(ge=0)]
    sha256: Sha256Hex
    source_kind: NonEmptyStr
    private_ref: NonEmptyStr

    @field_validator("private_ref")
    @classmethod
    def require_private_reference(cls, value: str) -> str:
        return _logical_ref(value, "private_ref")


class RemoteFunctionSpec(StrictContract):
    function_id: NonEmptyStr
    version: NonEmptyStr
    content_hash: Sha256Hex
    stage: R2ScanStage
    command: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    environment_ref: NonEmptyStr
    input_roles: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    output_roles: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    resource_profile_ref: NonEmptyStr
    success_checks: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    idempotency_key_fields: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    retry_policy: Literal["user_decision"] = "user_decision"

    @field_validator("command")
    @classmethod
    def require_safe_command(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not _SAFE_TOKEN.fullmatch(value) for value in values):
            raise ValueError("command contains shell control syntax")
        return values

    @field_validator("input_roles", "output_roles", "success_checks", "idempotency_key_fields")
    @classmethod
    def require_unique_values(cls, values: tuple[str, ...], info: Any) -> tuple[str, ...]:
        return _unique(values, info.field_name)

    @field_validator("environment_ref", "resource_profile_ref")
    @classmethod
    def require_logical_references(cls, value: str, info: Any) -> str:
        return _logical_ref(value, info.field_name)


class R2ScanCampaignState(StrictContract):
    project_id: NonEmptyStr
    campaign_version: Annotated[int, Field(ge=1)]
    current_stage: R2ScanStage
    registered_functions: tuple[NonEmptyStr, ...] = ()
    missing_functions: tuple[NonEmptyStr, ...] = ()
    input_manifest_hash: Sha256Hex | None = None
    completed_stage_results: tuple[Sha256Hex, ...] = ()
    pending_manifest: Sha256Hex | None = None
    running_attempts: tuple[NonEmptyStr, ...] = ()
    failed_attempts: tuple[NonEmptyStr, ...] = ()
    gate_results: dict[NonEmptyStr, GateDecision] = {}

    @model_validator(mode="after")
    def require_disjoint_attempts(self) -> R2ScanCampaignState:
        if set(self.running_attempts) & set(self.failed_attempts):
            raise ValueError("an attempt cannot be both running and failed")
        return self


class R2ScanStageManifest(StrictContract):
    project_id: NonEmptyStr
    stage: R2ScanStage
    function: RemoteFunctionSpec
    inputs: Annotated[tuple[RegisteredInput, ...], Field(min_length=1)]
    execution_profile_id: NonEmptyStr
    execution_profile_hash: Sha256Hex
    command: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    work_path: NonEmptyStr
    forward_files: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    backward_files: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    expected_outputs: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    success_checks: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    parent_artifact_hashes: tuple[Sha256Hex, ...]
    approval_hash: Sha256Hex
    content_hash: Sha256Hex
    gate_decision: GateDecision = GateDecision.HUMAN_REVIEW

    @field_validator("command")
    @classmethod
    def require_safe_command(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not _SAFE_TOKEN.fullmatch(value) for value in values):
            raise ValueError("command contains shell control syntax")
        return values

    @field_validator("work_path")
    @classmethod
    def require_relative_work_path(cls, value: str) -> str:
        return _relative_posix(value)

    @field_validator("forward_files", "backward_files", "expected_outputs")
    @classmethod
    def require_relative_unique_paths(
        cls, values: tuple[str, ...], info: Any
    ) -> tuple[str, ...]:
        checked = tuple(_relative_posix(value) for value in values)
        return _unique(checked, info.field_name)

    @model_validator(mode="after")
    def validate_bindings(self) -> R2ScanStageManifest:
        if self.function.stage is not self.stage:
            raise ValueError("function stage does not match manifest stage")
        if set(self.expected_outputs) - set(self.backward_files):
            raise ValueError("expected_outputs must be included in backward_files")
        expected = manifest_content_hash(self.model_dump(mode="json"))
        if self.content_hash != expected:
            raise ValueError("content_hash does not match manifest content")
        return self


class R2ScanStageResult(StrictContract):
    stage: R2ScanStage
    manifest_hash: Sha256Hex
    attempt_ids: tuple[NonEmptyStr, ...]
    scheduler_job_ids: tuple[NonEmptyStr, ...]
    successful_tasks: Annotated[int, Field(ge=0)]
    failed_tasks: Annotated[int, Field(ge=0)]
    output_hashes: dict[NonEmptyStr, Sha256Hex]
    validation_results: dict[NonEmptyStr, GateDecision]
    deviations: tuple[NonEmptyStr, ...] = ()
    gate_decision: GateDecision
    next_allowed_stage: R2ScanStage
