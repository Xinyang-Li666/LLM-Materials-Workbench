"""Auditable decision and resource-estimate contracts."""

from enum import StrEnum
from typing import Annotated

from pydantic import Field

from .common import NonEmptyStr, NonNegativeFloat, StrictContract
from .research import AutonomyLevel


class ApprovalState(StrEnum):
    PROPOSED = "proposed"
    NOT_REQUIRED = "not_required"
    APPROVED = "approved"
    REJECTED = "rejected"


Scalar = float | int | str | bool


class ParameterChange(StrictContract):
    previous: Scalar | None
    proposed: Scalar


class ResourceCost(StrictContract):
    gpu_hours: NonNegativeFloat = 0
    cpu_hours: NonNegativeFloat = 0
    storage_gb: NonNegativeFloat = 0
    walltime_hours: NonNegativeFloat = 0
    money: NonNegativeFloat = 0

    def is_zero(self) -> bool:
        return all(value == 0 for value in self.model_dump().values())


class DecisionRecord(StrictContract):
    decision_id: NonEmptyStr
    project_id: NonEmptyStr
    trigger: NonEmptyStr
    evidence_refs: Annotated[list[NonEmptyStr], Field(min_length=1)]
    candidates: Annotated[list[NonEmptyStr], Field(min_length=2)]
    selected_action: NonEmptyStr
    parameter_diff: dict[NonEmptyStr, ParameterChange]
    estimated_cost: ResourceCost
    permission_level: AutonomyLevel
    approval_state: ApprovalState
    stop_conditions: Annotated[list[NonEmptyStr], Field(min_length=1)]

    def approval_hash(self) -> str:
        """Hash the scientific action while excluding its mutable approval status."""
        from llm_materials.workflow.approval import content_hash

        return content_hash(self, ignored_fields={"approval_state"})

