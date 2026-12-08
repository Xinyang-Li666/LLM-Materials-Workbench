"""Strict identity and preparation contracts for self-diffusion execution."""

from __future__ import annotations

import math
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import Field, JsonValue, field_validator, model_validator

from llm_materials.analysis.diffusion_models import DiffusionAnalysisParameters
from llm_materials.analysis.models import UnitSystem
from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.contracts.decision import ResourceCost
from llm_materials.contracts.model import ModelUsageContract
from llm_materials.contracts.research import ResourceBudget
from llm_materials.execution.models import NormalizedExecutionState, ResourceRequest
from llm_materials.execution.strategy import ExecutionStrategyRequest
from llm_materials.potentials.dp import DPModelBinding
from llm_materials.recipes.diffusion import DiffusionParameters, DiffusionProtocol
from llm_materials.recipes.render import SimulationStatePoint

from .approval import content_hash


class DiffusionEvidenceLevel(StrEnum):
    USER_ATTESTED = "user_attested"
    INDEPENDENTLY_VALIDATED = "independently_validated"


class DiffusionExecutionStage(StrEnum):
    PREFLIGHT = "preflight"
    NPT_EQUILIBRATION = "npt_equilibration"
    FIXED_CELL_EQUILIBRATION = "fixed_cell_equilibration"
    PRODUCTION = "production"
    ANALYSIS = "analysis"


class DiffusionCase(StrictContract):
    case_id: NonEmptyStr
    state: SimulationStatePoint
    composition: Annotated[
        dict[NonEmptyStr, Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]],
        Field(min_length=1),
    ]
    phase: NonEmptyStr
    parameters: DiffusionParameters
    structure_ref: NonEmptyStr
    structure_hash: Sha256Hex
    structure_receipt_ref: NonEmptyStr
    structure_receipt_hash: Sha256Hex
    structure_composition_counts: Annotated[
        dict[NonEmptyStr, Annotated[int, Field(strict=True, gt=0)]], Field(min_length=1)
    ]

    @field_validator("structure_ref", "structure_receipt_ref")
    @classmethod
    def validate_references(cls, value: str) -> str:
        return _logical_reference(value)

    @model_validator(mode="after")
    def validate_case_identity(self) -> DiffusionCase:
        if not math.isclose(sum(self.composition.values()), 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("case composition must sum to one")
        keys = set(self.composition)
        if keys != set(self.state.elements) or keys != set(self.structure_composition_counts):
            raise ValueError(
                "state, composition, and structure integer counts must use identical elements"
            )
        total = sum(self.structure_composition_counts.values())
        for element, count in self.structure_composition_counts.items():
            if not math.isclose(
                self.composition[element], count / total, rel_tol=0.0, abs_tol=1e-12
            ):
                raise ValueError(
                    "composition must equal the exact normalized structure integer counts"
                )
        if not math.isclose(
            self.state.temperature_K,
            self.parameters.temperature_K,
            rel_tol=0.0,
            abs_tol=1e-12,
        ) or not math.isclose(
            self.state.pressure_GPa,
            self.parameters.pressure_GPa,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("parameters must describe the exact case state point")
        return self


class DiffusionModelEvidence(StrictContract):
    contract_ref: NonEmptyStr
    contract_hash: Sha256Hex
    model_sha256: Sha256Hex
    potential_sha256: Sha256Hex
    evidence_refs: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    evidence_hashes: Annotated[dict[NonEmptyStr, Sha256Hex], Field(min_length=1)]
    level: DiffusionEvidenceLevel
    allowed_case_ids: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]

    @field_validator("contract_ref")
    @classmethod
    def validate_contract_ref(cls, value: str) -> str:
        return _logical_reference(value)

    @field_validator("evidence_refs")
    @classmethod
    def validate_evidence_refs(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("evidence references must be unique")
        return tuple(_logical_reference(value) for value in values)

    @model_validator(mode="after")
    def bind_evidence_hashes(self) -> DiffusionModelEvidence:
        if set(self.evidence_hashes) != set(self.evidence_refs):
            raise ValueError("evidence hashes must exactly match evidence references")
        if len(set(self.allowed_case_ids)) != len(self.allowed_case_ids):
            raise ValueError("allowed_case_ids must be unique")
        return self


class DiffusionStageResourceLimit(StrictContract):
    resources: ResourceRequest
    max_tasks: Annotated[int, Field(strict=True, ge=1)]
    cost_summary: ResourceCost

    @model_validator(mode="after")
    def cover_declared_task_ceiling(self) -> DiffusionStageResourceLimit:
        hours = self.resources.walltime_minutes / 60 * self.max_tasks
        minima = {
            "gpu_hours": hours * self.resources.nodes * self.resources.gpu_per_node,
            "cpu_hours": hours * self.resources.nodes * self.resources.cpu_per_node,
            "walltime_hours": hours,
        }
        costs = self.cost_summary.model_dump()
        if any(costs[name] + 1e-12 < minimum for name, minimum in minima.items()):
            raise ValueError("stage cost summary does not cover its task/resource ceiling")
        return self


class DiffusionQualificationWindow(StrictContract):
    start_step: Annotated[int, Field(strict=True, ge=0)]
    end_step: Annotated[int, Field(strict=True, gt=0)]
    parameters: Annotated[dict[NonEmptyStr, JsonValue], Field(min_length=1)]

    @model_validator(mode="after")
    def require_positive_window(self) -> DiffusionQualificationWindow:
        if self.end_step <= self.start_step:
            raise ValueError("qualification window must have positive duration")
        return self


class DiffusionShortTestPackage(StrictContract):
    task_ref: NonEmptyStr
    task_hash: Sha256Hex
    source_hashes: Annotated[dict[NonEmptyStr, Sha256Hex], Field(min_length=1)]
    resources: ResourceRequest
    checker_ref: NonEmptyStr
    checker_hash: Sha256Hex

    @field_validator("task_ref", "checker_ref")
    @classmethod
    def validate_references(cls, value: str) -> str:
        return _logical_reference(value)


class DiffusionAnalysisPlan(StrictContract):
    """Pre-registered analysis intent before real trajectory artifacts exist."""

    analysis_id: NonEmptyStr
    study_id: NonEmptyStr
    parameters: DiffusionAnalysisParameters
    recipe_ref: NonEmptyStr
    unit_system: UnitSystem
    output_root: NonEmptyStr
    input_roles: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]

    @field_validator("output_root")
    @classmethod
    def validate_output_root(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or "\\" in value:
            raise ValueError("analysis output_root must be a relative POSIX path")
        return value

    @field_validator("input_roles")
    @classmethod
    def validate_input_roles(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("analysis input roles must be unique")
        return values


class DiffusionPreparationSnapshot(StrictContract):
    schema_version: Literal[1]
    project_id: NonEmptyStr
    campaign_kind: Literal["atomic_self_diffusion"]
    design_hash: Sha256Hex
    plan_hash: Sha256Hex
    cases: Annotated[tuple[DiffusionCase, ...], Field(min_length=1)]
    model_binding: DPModelBinding
    model_contract: ModelUsageContract
    model_evidence: DiffusionModelEvidence
    profile_ref: NonEmptyStr
    profile_hash: Sha256Hex
    resources_by_stage: dict[DiffusionExecutionStage, DiffusionStageResourceLimit]
    strategy: ExecutionStrategyRequest
    short_test_package: DiffusionShortTestPackage
    source_hashes: Annotated[dict[NonEmptyStr, Sha256Hex], Field(min_length=1)]
    qualification_windows: dict[DiffusionExecutionStage, DiffusionQualificationWindow]
    analysis_requests: Annotated[tuple[DiffusionAnalysisPlan, ...], Field(min_length=1)]
    budget: ResourceBudget
    execution_context_ref: NonEmptyStr
    collection_mode: Literal["server_archive", "control_transfer"]
    collection_parameters: Annotated[dict[NonEmptyStr, JsonValue], Field(min_length=1)]

    @field_validator("profile_ref", "execution_context_ref")
    @classmethod
    def validate_references(cls, value: str) -> str:
        return _logical_reference(value)

    @model_validator(mode="after")
    def validate_snapshot(self) -> DiffusionPreparationSnapshot:
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("diffusion case IDs must be unique")
        if set(self.model_evidence.allowed_case_ids) != set(case_ids):
            raise ValueError("allowed_case_ids must exactly match the declared cases")

        _bind_model_contract(self.model_binding, self.model_contract, self.model_evidence)
        for case in self.cases:
            self.model_binding.validate_elements(case.state.elements)
            self.model_binding.validate_state(
                temperature_K=case.state.temperature_K,
                pressure_GPa=case.state.pressure_GPa,
            )
            _validate_case_against_contract(case, self.model_contract)

        all_stages = set(DiffusionExecutionStage)
        if set(self.resources_by_stage) != all_stages:
            raise ValueError("resources_by_stage must cover every execution stage")
        required_windows = {
            DiffusionExecutionStage.NPT_EQUILIBRATION,
            DiffusionExecutionStage.FIXED_CELL_EQUILIBRATION,
            DiffusionExecutionStage.PRODUCTION,
        }
        if set(self.qualification_windows) != required_windows:
            raise ValueError("qualification windows must cover the three scientific stages")
        if (
            self.short_test_package.resources
            != self.resources_by_stage[DiffusionExecutionStage.PREFLIGHT].resources
        ):
            raise ValueError("short-test resources must match the frozen preflight resources")

        expected_tasks = _expected_stage_tasks(self.cases)
        for stage, count in expected_tasks.items():
            if self.resources_by_stage[stage].max_tasks < count:
                raise ValueError(f"stage task limit is too small for {stage.value}")
        _validate_budget(self.resources_by_stage, self.strategy, self.budget)

        analyses = [request.study_id for request in self.analysis_requests]
        if len(analyses) != len(set(analyses)) or set(analyses) != set(case_ids):
            raise ValueError("analysis requests must map exactly once to every case")

        project_refs = [
            self.model_evidence.contract_ref,
            *self.model_evidence.evidence_refs,
            self.short_test_package.task_ref,
            self.short_test_package.checker_ref,
            self.execution_context_ref,
        ]
        for case in self.cases:
            project_refs.extend((case.structure_ref, case.structure_receipt_ref))
        for reference in project_refs:
            _require_project_reference(reference, self.project_id)

        source_values = set(self.source_hashes.values())
        required_hashes = {
            self.model_binding.model_hash,
            self.model_evidence.potential_sha256,
        }
        required_hashes.update(case.structure_hash for case in self.cases)
        required_hashes.update(case.structure_receipt_hash for case in self.cases)
        if not required_hashes <= source_values:
            raise ValueError(
                "source_hashes must bind the model, structures, and structure receipts"
            )
        if self.source_hashes.get("model.pb") != self.model_binding.model_hash:
            raise ValueError("source_hashes model.pb must match the model binding")
        if self.source_hashes.get("potential.mod") != self.model_evidence.potential_sha256:
            raise ValueError("source_hashes potential.mod must match the potential hash")
        if self.collection_mode == "server_archive":
            archive_root = self.collection_parameters.get("archive_root")
            approved_root = self.collection_parameters.get("approved_persistent_root")
            if (
                not isinstance(archive_root, str)
                or not isinstance(approved_root, str)
                or not PurePosixPath(archive_root).is_absolute()
                or not PurePosixPath(approved_root).is_absolute()
                or not PurePosixPath(archive_root).is_relative_to(
                    PurePosixPath(approved_root)
                )
            ):
                raise ValueError(
                    "server archive must stay inside the approved persistent root"
                )
        return self


class DiffusionExecutionReceipt(StrictContract):
    project_id: NonEmptyStr
    case_id: NonEmptyStr
    protocol: DiffusionProtocol
    replica_id: NonEmptyStr
    stage: DiffusionExecutionStage
    preparation_hash: Sha256Hex
    submission_version: Annotated[int, Field(strict=True, ge=1)]
    submission_hash: Sha256Hex
    task_id: NonEmptyStr
    attempt_id: NonEmptyStr
    job_id: NonEmptyStr | None
    output_manifest_ref: NonEmptyStr
    output_manifest_hash: Sha256Hex
    qualification_ref: NonEmptyStr
    qualification_hash: Sha256Hex
    scheduler_status: NormalizedExecutionState
    output_status: Literal["complete", "incomplete", "invalid"]
    scientific_status: Literal["qualified", "unqualified", "pending"]
    failure_codes: tuple[NonEmptyStr, ...]

    @field_validator("output_manifest_ref", "qualification_ref")
    @classmethod
    def validate_references(cls, value: str) -> str:
        return _logical_reference(value)

    @model_validator(mode="after")
    def validate_receipt(self) -> DiffusionExecutionReceipt:
        _require_project_reference(self.output_manifest_ref, self.project_id)
        _require_project_reference(self.qualification_ref, self.project_id)
        if len(set(self.failure_codes)) != len(self.failure_codes):
            raise ValueError("failure codes must be unique")
        if self.scientific_status == "qualified" and self.failure_codes:
            raise ValueError("qualified scientific status cannot have failure codes")
        if self.scientific_status == "unqualified" and not self.failure_codes:
            raise ValueError("unqualified scientific status requires failure codes")
        if self.output_status != "complete" and self.scientific_status == "qualified":
            raise ValueError("incomplete output cannot have qualified scientific status")
        return self


def _logical_reference(value: str) -> str:
    if "\\" in value or "\0" in value:
        raise ValueError("reference must be a normalized logical reference")
    parsed = urlsplit(value)
    parts = PurePosixPath(parsed.path).parts
    if not parsed.scheme or ".." in parts:
        raise ValueError("reference must be a normalized logical reference without path traversal")
    return value


def _require_project_reference(reference: str, project_id: str) -> None:
    prefix = f"artifact://projects/{project_id}/"
    if not reference.startswith(prefix):
        raise ValueError(f"artifact reference does not belong to project {project_id}")


def _bind_model_contract(
    binding: DPModelBinding,
    contract: ModelUsageContract,
    evidence: DiffusionModelEvidence,
) -> None:
    expected_pair_coeff = "* * " + " ".join(
        element for element, _ in sorted(binding.type_map.items(), key=lambda item: item[1])
    )
    if evidence.contract_hash != content_hash(contract.model_dump(mode="json")):
        raise ValueError("contract hash must match the embedded model contract")
    if (
        binding.model_contract_id != contract.model_id
        or binding.model_ref != contract.file_ref
        or binding.model_hash != contract.file_hash
        or binding.model_format != contract.model_format
        or binding.type_map != contract.type_map
        or binding.temperature_range_K
        != (contract.temperature_range_K.minimum, contract.temperature_range_K.maximum)
        or binding.pressure_range_GPa
        != (contract.pressure_range_GPa.minimum, contract.pressure_range_GPa.maximum)
        or set(binding.supported_computes) != set(contract.supported_properties)
        or binding.pair_coeff != expected_pair_coeff
    ):
        raise ValueError(
            "model binding must exactly match the model contract and complete type map"
        )
    if evidence.model_sha256 != binding.model_hash:
        raise ValueError("model hash must match the actual binding")


def _validate_case_against_contract(case: DiffusionCase, contract: ModelUsageContract) -> None:
    if case.phase not in contract.structure_types:
        raise ValueError("case phase is outside the model contract")
    for element, fraction in case.composition.items():
        bounds = contract.composition_ranges.get(element)
        if bounds is None or not bounds.minimum <= fraction <= bounds.maximum:
            raise ValueError("case composition is outside the model contract")


def _expected_stage_tasks(
    cases: tuple[DiffusionCase, ...],
) -> dict[DiffusionExecutionStage, int]:
    replica_count = sum(len(case.parameters.replica_seeds) for case in cases)
    return {
        DiffusionExecutionStage.PREFLIGHT: 1,
        DiffusionExecutionStage.NPT_EQUILIBRATION: replica_count,
        DiffusionExecutionStage.FIXED_CELL_EQUILIBRATION: replica_count,
        DiffusionExecutionStage.PRODUCTION: replica_count,
        DiffusionExecutionStage.ANALYSIS: replica_count,
    }


def _validate_budget(
    stages: dict[DiffusionExecutionStage, DiffusionStageResourceLimit],
    strategy: ExecutionStrategyRequest,
    budget: ResourceBudget,
) -> None:
    totals = {
        name: sum(getattr(stage.cost_summary, name) for stage in stages.values())
        for name in ("gpu_hours", "cpu_hours", "storage_gb", "walltime_hours", "money")
    }
    limits = {
        "gpu_hours": budget.gpu_hours,
        "cpu_hours": budget.cpu_hours,
        "storage_gb": budget.storage_gb,
        "walltime_hours": budget.walltime_hours,
        "money": budget.money_limit,
    }
    if any(totals[name] > limits[name] + 1e-12 for name in totals):
        raise ValueError("stage resource costs exceed the frozen budget")
    task_ceiling = sum(stage.max_tasks for stage in stages.values())
    if budget.max_attempts < task_ceiling:
        raise ValueError("budget max_attempts is below the stage task ceilings")
    concurrency = strategy.max_unfinished or strategy.max_running
    if concurrency is None or concurrency > budget.max_concurrent_jobs:
        raise ValueError("execution strategy exceeds the budget concurrency limit")
