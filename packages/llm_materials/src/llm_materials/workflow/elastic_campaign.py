"""Persistent two-stage coordination for production elastic campaigns."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from enum import StrEnum
from typing import Annotated, cast

from pydantic import Field, JsonValue

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.execution.strategy import ExecutionStrategyRequest
from llm_materials.recipes.elastic import (
    CellMatrix,
    ElasticInputBundle,
    InternalRelaxation,
    VoigtMode,
    validate_elastic_input_geometry,
)

from .approval import content_hash
from .artifacts import CheckOutcome, ResearchArtifactStore, ResearchArtifactType

ELASTIC_GEOMETRY_CHECKER_VERSION = "elastic-geometry-v1"


class ElasticStage(StrEnum):
    REFERENCE_RELAX = "reference_relax"
    STRAIN = "strain"


class ElasticBindingSet(StrictContract):
    potential_hash: Sha256Hex
    mapping_hash: Sha256Hex
    recipe_hash: Sha256Hex
    profile_hash: Sha256Hex
    model_contract_hash: Sha256Hex
    resource_hash: Sha256Hex


class ElasticReferenceStructure(StrictContract):
    material_key: NonEmptyStr
    material_id: NonEmptyStr
    formula: NonEmptyStr
    structure_hash: Sha256Hex


class ElasticCampaignTask(StrictContract):
    task_id: NonEmptyStr
    material_key: NonEmptyStr
    stage: ElasticStage
    structure_hash: Sha256Hex
    input_hash: Sha256Hex
    execution_input_hash: Sha256Hex | None = None
    mode: NonEmptyStr | None = None
    engineering_strain: float | None = None
    fixed_cell: bool = False
    internal_relaxation: NonEmptyStr | None = None


class ElasticPreparedAttempt(StrictContract):
    task_id: NonEmptyStr
    attempt_id: NonEmptyStr
    input_hash: Sha256Hex
    execution_input_hash: Sha256Hex | None = None
    static_report_hash: Sha256Hex
    preflight_hash: Sha256Hex


class ElasticRelaxedReference(StrictContract):
    material_key: NonEmptyStr
    relaxed_structure_hash: Sha256Hex
    max_force_eV_per_A: float
    residual_stress_GPa: tuple[float, float, float, float, float, float]
    iterations: int
    evaluations: int
    converged: bool


FiniteStress = Annotated[float, Field(allow_inf_nan=False)]


class ElasticReferenceQualification(StrictContract):
    """Approved limits frozen with the reference manifest; defaults support legacy records."""

    max_force_eV_per_A: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 1.0e-8
    stress_tolerance_GPa: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.02
    target_stress_GPa: tuple[
        FiniteStress, FiniteStress, FiniteStress, FiniteStress, FiniteStress, FiniteStress
    ] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    max_iterations: Annotated[int, Field(gt=0)] = 1000
    max_evaluations: Annotated[int, Field(gt=0)] = 10000


class ElasticStageManifest(StrictContract):
    stage: ElasticStage
    request_hash: Sha256Hex
    bindings: ElasticBindingSet
    structures: tuple[ElasticReferenceStructure, ...]
    tasks: tuple[ElasticCampaignTask, ...]
    attempts: tuple[ElasticPreparedAttempt, ...]
    reference_qualification: ElasticReferenceQualification = Field(
        default_factory=ElasticReferenceQualification
    )
    execution_strategy: ExecutionStrategyRequest | None = None


class ElasticCampaignState(StrictContract):
    stage: ElasticStage
    request_hash: Sha256Hex
    manifest_version: int
    manifest_hash: Sha256Hex
    task_ids: tuple[NonEmptyStr, ...]


class ElasticPreparationOutcome(StrictContract):
    stage: ElasticStage
    manifest_version: int
    manifest_hash: Sha256Hex
    task_ids: tuple[NonEmptyStr, ...]


PrepareAttempt = Callable[[ElasticCampaignTask], ElasticPreparedAttempt]


class ElasticCampaignCoordinator:
    """Prepare immutable elastic stages without ever submitting an attempt."""

    def __init__(
        self,
        artifacts: ResearchArtifactStore,
        *,
        project_id: str,
        prepare_attempt: PrepareAttempt,
        execution_strategy: ExecutionStrategyRequest | None = None,
    ) -> None:
        self._artifacts = artifacts
        self._project_id = project_id
        self._prepare_attempt = prepare_attempt
        self._execution_strategy = execution_strategy

    def prepare_reference_stage(
        self,
        structures: tuple[ElasticReferenceStructure, ...],
        bindings: ElasticBindingSet,
        *,
        qualification: ElasticReferenceQualification | None = None,
    ) -> ElasticPreparationOutcome:
        ordered = _validated_reference_structures(structures)
        qualification = qualification or ElasticReferenceQualification()
        qualification_payload = (
            {}
            if qualification == ElasticReferenceQualification()
            else {"reference_qualification": qualification.model_dump(mode="json")}
        )
        strategy_payload = (
            {"execution_strategy": self._execution_strategy.model_dump(mode="json")}
            if self._execution_strategy is not None
            else {}
        )
        request_hash = content_hash(
            {
                "stage": ElasticStage.REFERENCE_RELAX.value,
                "structures": [item.model_dump(mode="json") for item in ordered],
                "bindings": bindings.model_dump(mode="json"),
                **qualification_payload,
                **strategy_payload,
            }
        )
        existing = self._latest_state()
        if existing is not None:
            if (
                existing.stage is not ElasticStage.REFERENCE_RELAX
                or existing.request_hash != request_hash
            ):
                raise ValueError("elastic campaign already has different prepared inputs")
            return _outcome(existing)

        tasks = tuple(
            ElasticCampaignTask(
                task_id=f"reference-relax-{item.material_key}",
                material_key=item.material_key,
                stage=ElasticStage.REFERENCE_RELAX,
                structure_hash=item.structure_hash,
                input_hash=content_hash(
                    {
                        "stage": ElasticStage.REFERENCE_RELAX.value,
                        "material_key": item.material_key,
                        "structure_hash": item.structure_hash,
                        "bindings": bindings.model_dump(mode="json"),
                        **qualification_payload,
                    }
                ),
                internal_relaxation="cell_and_internal",
            )
            for item in ordered
        )
        attempts = tuple(self._prepare_attempt(task) for task in tasks)
        _validate_attempts(tasks, attempts)
        tasks = _bind_execution_inputs(
            tasks, attempts, required=self._execution_strategy is not None
        )

        manifest = ElasticStageManifest(
            stage=ElasticStage.REFERENCE_RELAX,
            request_hash=request_hash,
            bindings=bindings,
            structures=ordered,
            tasks=tasks,
            attempts=attempts,
            reference_qualification=qualification,
            execution_strategy=self._execution_strategy,
        )
        artifact = self._artifacts.write_next(
            self._project_id,
            ResearchArtifactType.SUBMISSION,
            cast("dict[str, JsonValue]", manifest.model_dump(mode="json")),
        )
        state = ElasticCampaignState(
            stage=ElasticStage.REFERENCE_RELAX,
            request_hash=request_hash,
            manifest_version=artifact.version,
            manifest_hash=artifact.content_hash,
            task_ids=tuple(item.task_id for item in tasks),
        )
        self._artifacts.write_next(
            self._project_id,
            ResearchArtifactType.CAMPAIGN_STATE,
            cast("dict[str, JsonValue]", state.model_dump(mode="json")),
        )
        return _outcome(state)

    def prepare_strain_stage(
        self,
        relaxed: tuple[ElasticRelaxedReference, ...],
        bundles: dict[str, ElasticInputBundle],
        bindings: ElasticBindingSet,
        *,
        reference_cells: Mapping[str, CellMatrix],
    ) -> ElasticPreparationOutcome:
        previous = self._latest_state()
        if previous is None:
            raise ValueError("reference stage must be prepared before the strain stage")
        if set(reference_cells) != set(bundles):
            raise ValueError("elastic geometry requires one reference cell per material")

        reference_manifest = self._reference_manifest()
        if (
            self._execution_strategy is not None
            and self._execution_strategy != reference_manifest.execution_strategy
        ):
            raise ValueError("execution strategy must match the frozen reference strategy")
        source_by_key = {item.material_key: item for item in reference_manifest.structures}
        if set(bundles) != set(source_by_key):
            raise ValueError("strain bundles must match the frozen reference material set")
        if bindings != reference_manifest.bindings:
            raise ValueError("strain bindings must match the frozen reference bindings")
        results = _validated_relaxed_references(
            relaxed, set(source_by_key), reference_manifest.reference_qualification
        )
        structures = tuple(
            ElasticReferenceStructure(
                material_key=key,
                material_id=source_by_key[key].material_id,
                formula=source_by_key[key].formula,
                structure_hash=results[key].relaxed_structure_hash,
            )
            for key in sorted(source_by_key)
        )
        tasks: list[ElasticCampaignTask] = []
        for structure in structures:
            bundle = bundles[structure.material_key]
            _validate_bundle_tasks(bundle)
            for item in sorted(
                bundle.tasks,
                key=lambda task: (
                    tuple(VoigtMode).index(task.mode),
                    abs(task.engineering_strain),
                    task.engineering_strain,
                ),
            ):
                if item.internal_relaxation is not InternalRelaxation.RELAXED_ION:
                    raise ValueError("strain stage requires relaxed-ion method-card tasks")
                task_id = f"strain-{structure.material_key}-{item.task_id}"
                tasks.append(
                    ElasticCampaignTask(
                        task_id=task_id,
                        material_key=structure.material_key,
                        stage=ElasticStage.STRAIN,
                        structure_hash=structure.structure_hash,
                        input_hash=content_hash(item.model_dump(mode="json")),
                        mode=item.mode.value,
                        engineering_strain=item.engineering_strain,
                        fixed_cell=True,
                        internal_relaxation=item.internal_relaxation.value,
                    )
                )
        task_tuple = tuple(tasks)
        if len({item.task_id for item in task_tuple}) != len(task_tuple):
            raise ValueError("strain stage must contain unique task IDs")
        request_hash = content_hash(
            {
                "stage": ElasticStage.STRAIN.value,
                "relaxed": [results[key].model_dump(mode="json") for key in sorted(results)],
                "bindings": bindings.model_dump(mode="json"),
                "reference_cells": reference_cells,
                "geometry_checker_version": ELASTIC_GEOMETRY_CHECKER_VERSION,
                "tasks": [
                    item.model_dump(mode="json", exclude={"execution_input_hash"})
                    for item in task_tuple
                ],
            }
        )
        if previous.stage is ElasticStage.STRAIN:
            if previous.request_hash != request_hash:
                raise ValueError("elastic campaign already has different prepared inputs")
            return _outcome(previous)

        def check_geometry() -> CheckOutcome:
            for material_key, bundle in bundles.items():
                for item in bundle.tasks:
                    try:
                        geometry = validate_elastic_input_geometry(
                            reference_cells[material_key], item
                        )
                    except ValueError as exc:
                        raise ValueError(
                            f"elastic geometry cannot be validated: {material_key}/{item.task_id}"
                        ) from exc
                    if not geometry.passed:
                        raise ValueError(
                            f"elastic geometry mismatch: {material_key}/{item.task_id} "
                            f"components={geometry.failed_components}"
                        )
            return CheckOutcome(status="passed")

        self._artifacts.run_check_once(
            self._project_id,
            "elastic-strain-geometry",
            dependency_hashes={"request": request_hash},
            checker_version=ELASTIC_GEOMETRY_CHECKER_VERSION,
            checker=check_geometry,
        )
        attempts = tuple(self._prepare_attempt(task) for task in task_tuple)
        _validate_attempts(task_tuple, attempts)
        task_tuple = _bind_execution_inputs(
            task_tuple, attempts, required=reference_manifest.execution_strategy is not None
        )
        manifest = ElasticStageManifest(
            stage=ElasticStage.STRAIN,
            request_hash=request_hash,
            bindings=bindings,
            structures=structures,
            tasks=task_tuple,
            attempts=attempts,
            reference_qualification=reference_manifest.reference_qualification,
            execution_strategy=reference_manifest.execution_strategy,
        )
        artifact = self._artifacts.write_next(
            self._project_id,
            ResearchArtifactType.SUBMISSION,
            cast("dict[str, JsonValue]", manifest.model_dump(mode="json")),
        )
        state = ElasticCampaignState(
            stage=ElasticStage.STRAIN,
            request_hash=request_hash,
            manifest_version=artifact.version,
            manifest_hash=artifact.content_hash,
            task_ids=tuple(item.task_id for item in task_tuple),
        )
        self._artifacts.write_next(
            self._project_id,
            ResearchArtifactType.CAMPAIGN_STATE,
            cast("dict[str, JsonValue]", state.model_dump(mode="json")),
        )
        return _outcome(state)

    def _reference_manifest(self) -> ElasticStageManifest:
        last = (
            self._artifacts.next_version(self._project_id, ResearchArtifactType.CAMPAIGN_STATE) - 1
        )
        for version in range(last, 0, -1):
            artifact = self._artifacts.read(
                self._project_id, ResearchArtifactType.CAMPAIGN_STATE, version
            )
            if artifact is None:
                continue
            state = ElasticCampaignState.model_validate(artifact.content)
            if state.stage is not ElasticStage.REFERENCE_RELAX:
                continue
            submission = self._artifacts.read(
                self._project_id, ResearchArtifactType.SUBMISSION, state.manifest_version
            )
            if submission is None or submission.content_hash != state.manifest_hash:
                raise ValueError("reference submission artifact identity mismatch")
            manifest = ElasticStageManifest.model_validate(submission.content)
            if (
                manifest.stage is not ElasticStage.REFERENCE_RELAX
                or manifest.request_hash != state.request_hash
                or tuple(task.task_id for task in manifest.tasks) != state.task_ids
            ):
                raise ValueError("reference submission does not match campaign state")
            return manifest
        raise ValueError("reference submission artifact is unavailable")

    def _latest_state(self) -> ElasticCampaignState | None:
        version = (
            self._artifacts.next_version(self._project_id, ResearchArtifactType.CAMPAIGN_STATE) - 1
        )
        if version < 1:
            return None
        artifact = self._artifacts.read(
            self._project_id,
            ResearchArtifactType.CAMPAIGN_STATE,
            version,
        )
        if artifact is None:
            return None
        return ElasticCampaignState.model_validate(artifact.content)


def _validated_reference_structures(
    structures: tuple[ElasticReferenceStructure, ...],
) -> tuple[ElasticReferenceStructure, ...]:
    by_key = {item.material_key: item for item in structures}
    if not structures or len(by_key) != len(structures):
        raise ValueError("reference stage requires nonempty unique material keys")
    return tuple(by_key[key] for key in sorted(by_key))


def _validated_relaxed_references(
    values: tuple[ElasticRelaxedReference, ...],
    expected: set[str],
    limits: ElasticReferenceQualification,
) -> dict[str, ElasticRelaxedReference]:
    by_key = {item.material_key: item for item in values}
    if len(by_key) != len(values) or set(by_key) != expected:
        raise ValueError("reference qualification must match frozen reference materials")
    for item in values:
        finite = math.isfinite(item.max_force_eV_per_A) and all(
            math.isfinite(value) for value in item.residual_stress_GPa
        )
        qualified = (
            item.converged
            and finite
            and 0 <= item.max_force_eV_per_A <= limits.max_force_eV_per_A
            and all(
                abs(value - target) <= limits.stress_tolerance_GPa
                for value, target in zip(
                    item.residual_stress_GPa, limits.target_stress_GPa, strict=True
                )
            )
            and 0 <= item.iterations < limits.max_iterations
            and 0 <= item.evaluations < limits.max_evaluations
        )
        if not qualified:
            raise ValueError(f"reference qualification failed for {item.material_key}")
    return by_key


def _validate_bundle_tasks(bundle: ElasticInputBundle) -> None:
    """Require the existing six-mode, signed finite-strain method's full matrix."""
    pairs = [(task.mode, task.engineering_strain) for task in bundle.tasks]
    magnitudes = {abs(strain) for _, strain in pairs}
    expected = {
        (mode, sign * magnitude)
        for mode in VoigtMode
        for magnitude in magnitudes
        for sign in (-1, 1)
    }
    if (
        not pairs
        or any(not math.isfinite(value) or value <= 0 or value > 0.02 for value in magnitudes)
        or len({task.task_id for task in bundle.tasks}) != len(pairs)
        or len(set(pairs)) != len(pairs)
        or set(pairs) != expected
    ):
        raise ValueError("elastic method-card tasks require complete unique signed mode pairs")


def _validate_attempts(
    tasks: tuple[ElasticCampaignTask, ...],
    attempts: tuple[ElasticPreparedAttempt, ...],
) -> None:
    expected = tuple((item.task_id, item.input_hash) for item in tasks)
    actual = tuple((item.task_id, item.input_hash) for item in attempts)
    if actual != expected:
        raise ValueError("prepared attempt identities do not match campaign tasks")


def _bind_execution_inputs(
    tasks: tuple[ElasticCampaignTask, ...],
    attempts: tuple[ElasticPreparedAttempt, ...],
    *,
    required: bool,
) -> tuple[ElasticCampaignTask, ...]:
    if required and any(item.execution_input_hash is None for item in attempts):
        raise ValueError(
            "execution strategy requires actual execution_input_hash for every attempt"
        )
    return tuple(
        task.model_copy(update={"execution_input_hash": attempt.execution_input_hash})
        for task, attempt in zip(tasks, attempts, strict=True)
    )


def _outcome(state: ElasticCampaignState) -> ElasticPreparationOutcome:
    return ElasticPreparationOutcome(
        stage=state.stage,
        manifest_version=state.manifest_version,
        manifest_hash=state.manifest_hash,
        task_ids=state.task_ids,
    )
