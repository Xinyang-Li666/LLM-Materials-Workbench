"""Research agreement and bounded resource contracts."""

from enum import StrEnum
from typing import Annotated

from pydantic import Field, model_validator

from .common import (
    NonEmptyStr,
    NonNegativeFloat,
    NumericRange,
    Sha256Hex,
    StrictContract,
)


class StudyKind(StrEnum):
    ELASTIC = "elastic"
    DIFFUSION = "diffusion"
    THERMAL_CONDUCTIVITY = "thermal_conductivity"


class SimulationProtocol(StrEnum):
    NPT = "npt"
    NPT_NVT_NVE = "npt_nvt_nve"


class AutonomyLevel(StrEnum):
    L0 = "L0"
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"


class StudyDefinition(StrictContract):
    study_id: NonEmptyStr
    kind: StudyKind
    protocol: SimulationProtocol


class ResourceBudget(StrictContract):
    gpu_hours: NonNegativeFloat
    cpu_hours: NonNegativeFloat
    storage_gb: NonNegativeFloat
    walltime_hours: NonNegativeFloat
    max_concurrent_jobs: Annotated[int, Field(ge=1)]
    max_attempts: Annotated[int, Field(ge=1)]
    currency_code: Annotated[str, Field(pattern=r"^[A-Z]{3}$")] | None
    money_limit: NonNegativeFloat

    @model_validator(mode="after")
    def require_currency_for_spending(self) -> "ResourceBudget":
        if self.money_limit > 0 and self.currency_code is None:
            raise ValueError("currency_code is required when money_limit is positive")
        return self


class AutonomyPolicy(StrictContract):
    default_level: AutonomyLevel
    permitted_actions: Annotated[list[NonEmptyStr], Field(min_length=1)]
    parameter_bounds: dict[NonEmptyStr, NumericRange]


class DataPolicy(StrictContract):
    allow_public_metadata: bool
    allow_public_fulltext: bool = False
    allow_user_supplied_documents: bool = True


class ResearchContract(StrictContract):
    """Versioned agreement reached before any simulation work begins."""

    project_id: NonEmptyStr
    revision: Annotated[int, Field(ge=1)]
    scientific_goal: NonEmptyStr
    hypotheses: Annotated[list[NonEmptyStr], Field(min_length=1)]
    success_criteria: Annotated[list[NonEmptyStr], Field(min_length=1)]
    material_systems: Annotated[list[NonEmptyStr], Field(min_length=1)]
    structure_plan: Annotated[dict[NonEmptyStr, object], Field(min_length=1)]
    model_contract_id: NonEmptyStr
    studies: Annotated[list[StudyDefinition], Field(min_length=1)]
    budget: ResourceBudget
    autonomy_policy: AutonomyPolicy
    data_policy: DataPolicy
    deliverables: Annotated[list[NonEmptyStr], Field(min_length=1)]
    unresolved_items: list[NonEmptyStr]
    content_hash: Sha256Hex
