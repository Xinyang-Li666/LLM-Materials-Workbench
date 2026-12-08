"""Safe Codex-facing views of unified orchestration state."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Literal

from pydantic import Field, field_validator, model_validator

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract

from .states import WorkflowPhase


class PauseCode(StrEnum):
    USER_INPUT_REQUIRED = "USER_INPUT_REQUIRED"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    CAPABILITY_UNAVAILABLE = "CAPABILITY_UNAVAILABLE"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    EXTERNAL_STATE_UNCERTAIN = "EXTERNAL_STATE_UNCERTAIN"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    SCIENTIFIC_CONFLICT = "SCIENTIFIC_CONFLICT"
    TERMINAL_FAILURE = "TERMINAL_FAILURE"


class PendingApproval(StrictContract):
    artifact_type: NonEmptyStr
    artifact_version: int = Field(ge=1)
    artifact_hash: Sha256Hex
    proposed_action: NonEmptyStr


class ModelSourceSummary(StrictContract):
    model_id: NonEmptyStr
    role: NonEmptyStr
    route_reason: NonEmptyStr
    reported_model_id: NonEmptyStr | None = None
    review_independence: NonEmptyStr | None = None
    desired_model: NonEmptyStr | None = None
    actual_model: NonEmptyStr | None = None
    desired_effort: NonEmptyStr | None = None
    actual_effort: NonEmptyStr | None = None
    fallback: bool = False
    invocation_id: NonEmptyStr | None = None
    dispatch_id: NonEmptyStr | None = None

    @field_validator(
        "model_id",
        "role",
        "route_reason",
        "reported_model_id",
        "desired_model",
        "actual_model",
        "desired_effort",
        "actual_effort",
        "invocation_id",
        "dispatch_id",
    )
    @classmethod
    def reject_sensitive_values(cls, value: str | None) -> str | None:
        if value is not None:
            _require_safe_summary(value)
        return value


class EvidenceSourceSummary(StrictContract):
    evidence_id: NonEmptyStr
    title: NonEmptyStr
    grade: Literal["A", "B", "C", "D"]
    locator: NonEmptyStr

    @field_validator("evidence_id", "title", "locator")
    @classmethod
    def reject_sensitive_values(cls, value: str) -> str:
        _require_safe_summary(value)
        return value

    @field_validator("locator")
    @classmethod
    def require_reference_locator(cls, value: str) -> str:
        if not value.startswith(("artifact://", "knowledge://", "https://")):
            raise ValueError("evidence summary locator must be a safe reference")
        return value


class OrchestrationResult(StrictContract):
    project_id: NonEmptyStr
    phase: WorkflowPhase
    completed_steps: tuple[NonEmptyStr, ...]
    pause_code: PauseCode | None
    message: NonEmptyStr
    pending_approval: PendingApproval | None
    unresolved_questions: tuple[NonEmptyStr, ...]
    next_safe_actions: tuple[NonEmptyStr, ...]
    requires_user_action: bool
    model_sources: tuple[ModelSourceSummary, ...]
    evidence_sources: tuple[EvidenceSourceSummary, ...]

    @model_validator(mode="after")
    def require_complete_pause_view(self) -> OrchestrationResult:
        if self.pause_code is not None and not self.next_safe_actions:
            raise ValueError("paused orchestration requires next safe actions")
        if (
            self.pause_code is PauseCode.APPROVAL_REQUIRED
            and self.pending_approval is None
        ):
            raise ValueError("approval pause requires pending approval details")
        return self


_SENSITIVE = re.compile(
    r"(?i)(bearer\s+|api[_-]?key|-----begin|\.pb(?:$|\s)|private-paper-full-text|[a-z]:[/\\])"
)


def _require_safe_summary(value: str) -> None:
    if len(value) > 500 or _SENSITIVE.search(value):
        raise ValueError("source summary contains sensitive or full-text-like content")
