"""Hash-bound preparation and qualification gates for staged diffusion runs."""

from __future__ import annotations

from enum import StrEnum
from functools import wraps
from typing import cast

from filelock import FileLock
from pydantic import JsonValue

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.recipes.diffusion import DiffusionTaskInput

from .approval import content_hash
from .artifacts import ResearchArtifactStore, ResearchArtifactType


class DiffusionStage(StrEnum):
    NPT_EQUILIBRATION = "npt_equilibration"
    FIXED_CELL_EQUILIBRATION = "fixed_cell_equilibration"
    PRODUCTION = "production"


_NEXT_STAGE = {
    DiffusionStage.NPT_EQUILIBRATION: DiffusionStage.FIXED_CELL_EQUILIBRATION,
    DiffusionStage.FIXED_CELL_EQUILIBRATION: DiffusionStage.PRODUCTION,
}


class DiffusionCampaignBindings(StrictContract):
    design_hash: Sha256Hex
    plan_hash: Sha256Hex
    recipe_hash: Sha256Hex
    model_hash: Sha256Hex
    mapping_hash: Sha256Hex
    profile_hash: Sha256Hex
    resource_hash: Sha256Hex
    source_hash: Sha256Hex


class DiffusionStageManifest(StrictContract):
    campaign_id: NonEmptyStr | None = None
    stage: DiffusionStage
    request_hash: Sha256Hex
    bindings: DiffusionCampaignBindings
    tasks: tuple[DiffusionTaskInput, ...]
    parent_manifest_hash: Sha256Hex | None


class DiffusionCampaignState(StrictContract):
    campaign_id: NonEmptyStr | None = None
    stage: DiffusionStage
    request_hash: Sha256Hex
    manifest_version: int
    manifest_hash: Sha256Hex
    task_ids: tuple[NonEmptyStr, ...]
    parent_manifest_hash: Sha256Hex | None
    qualified: bool | None = None
    qualification_source_hash: Sha256Hex | None = None
    failure_codes: tuple[NonEmptyStr, ...] = ()


class DiffusionPreparationOutcome(StrictContract):
    campaign_id: NonEmptyStr | None = None
    stage: DiffusionStage
    manifest_version: int
    manifest_hash: Sha256Hex
    task_ids: tuple[NonEmptyStr, ...]
    parent_manifest_hash: Sha256Hex | None


def _serialized(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        directory = self._artifacts.project_directory(self._project_id)
        directory.mkdir(parents=True, exist_ok=True)
        with FileLock(directory / ".diffusion-preparation.lock", timeout=10):
            return method(self, *args, **kwargs)

    return wrapped


class DiffusionCampaignCoordinator:
    """Persist stage inputs and qualification without submitting external work."""

    def __init__(
        self, artifacts: ResearchArtifactStore, *, project_id: str, campaign_id: str | None = None
    ) -> None:
        self._artifacts = artifacts
        self._project_id = project_id
        if campaign_id is not None and not campaign_id.strip():
            raise ValueError("campaign_id must be nonempty")
        self._campaign_id = campaign_id
        self._manifest_type = (
            ResearchArtifactType.DIFFUSION_PREPARATION
            if campaign_id is not None
            else ResearchArtifactType.SUBMISSION
        )
        self._state_type = (
            ResearchArtifactType.DIFFUSION_STATE
            if campaign_id is not None
            else ResearchArtifactType.CAMPAIGN_STATE
        )

    @_serialized
    def prepare_stage(
        self,
        *,
        stage: DiffusionStage,
        bindings: DiffusionCampaignBindings,
        tasks: tuple[DiffusionTaskInput, ...],
        parent_manifest_hash: str | None = None,
    ) -> DiffusionPreparationOutcome:
        _validate_tasks(stage, tasks)
        state = self._latest_state()
        if state is None:
            if stage is not DiffusionStage.NPT_EQUILIBRATION or parent_manifest_hash is not None:
                raise ValueError("campaign must begin with NPT equilibration")
        elif state.stage is stage:
            request_hash = _request_hash(
                stage, bindings, tasks, parent_manifest_hash, self._campaign_id
            )
            if state.request_hash != request_hash:
                raise ValueError("campaign stage is frozen to different bindings or task inputs")
            self._read_manifest(state)
            return _outcome(state)
        else:
            expected_stage = _NEXT_STAGE.get(state.stage)
            if expected_stage is not stage:
                raise ValueError("diffusion stages must follow the frozen NPT–NVT–production order")
            if state.qualified is not True:
                raise ValueError("parent qualification is missing or not qualified")
            if state.manifest_hash != parent_manifest_hash:
                raise ValueError("parent manifest hash does not match the qualified stage")
            if self._campaign_id is not None and any(
                not task.depends_on or not set(task.depends_on).issubset(state.task_ids)
                for task in tasks
            ):
                raise ValueError("task dependencies must belong to the qualified parent stage")
            previous_manifest = self._read_manifest(state)
            if previous_manifest.bindings != bindings:
                raise ValueError("diffusion campaign bindings changed between stages")

        request_hash = _request_hash(
            stage, bindings, tasks, parent_manifest_hash, self._campaign_id
        )
        manifest = DiffusionStageManifest(
            campaign_id=self._campaign_id,
            stage=stage,
            request_hash=request_hash,
            bindings=bindings,
            tasks=tasks,
            parent_manifest_hash=parent_manifest_hash,
        )
        content = cast(
            "dict[str, JsonValue]",
            manifest.model_dump(
                mode="json", exclude={"campaign_id"} if self._campaign_id is None else set()
            ),
        )
        artifact = None
        # A crash can occur after the immutable manifest write but before state write.
        # Recover that exact manifest; do not create another version on restart.
        if self._campaign_id is not None:
            for version in range(
                1, self._artifacts.next_version(self._project_id, self._manifest_type)
            ):
                candidate = self._artifacts.read(self._project_id, self._manifest_type, version)
                if (
                    candidate is not None
                    and candidate.content.get("campaign_id") == self._campaign_id
                    and candidate.content.get("stage") == stage.value
                ):
                    if candidate.content_hash != content_hash(content):
                        raise ValueError("campaign stage is frozen to different task inputs")
                    artifact = candidate
                    break
        if artifact is None:
            artifact = self._artifacts.write_next(self._project_id, self._manifest_type, content)
        new_state = DiffusionCampaignState(
            campaign_id=self._campaign_id,
            stage=stage,
            request_hash=request_hash,
            manifest_version=artifact.version,
            manifest_hash=artifact.content_hash,
            task_ids=tuple(task.task_id for task in tasks),
            parent_manifest_hash=parent_manifest_hash,
        )
        self._write_state(new_state)
        return _outcome(new_state)

    @_serialized
    def record_qualification(
        self,
        *,
        stage: DiffusionStage,
        source_hash: str,
        qualified: bool,
        failure_codes: tuple[str, ...],
        parent_manifest_hash: str,
    ) -> DiffusionCampaignState:
        state = self._latest_state()
        if state is None or state.stage is not stage:
            raise ValueError("qualification stage does not match the latest prepared stage")
        if state.manifest_hash != parent_manifest_hash:
            raise ValueError("qualification is not bound to the latest stage manifest")
        if qualified == bool(failure_codes):
            raise ValueError("qualification status and failure codes disagree")
        if state.qualified is not None:
            if (
                state.qualification_source_hash != source_hash
                or state.qualified != qualified
                or state.failure_codes != failure_codes
            ):
                raise ValueError("stage qualification is immutable once recorded")
            return state
        updated = DiffusionCampaignState.model_validate(
            {
                **state.model_dump(),
                "qualified": qualified,
                "qualification_source_hash": source_hash,
                "failure_codes": failure_codes,
            }
        )
        self._write_state(updated)
        return updated

    def _write_state(self, state: DiffusionCampaignState) -> None:
        self._artifacts.write_next(
            self._project_id,
            self._state_type,
            cast(
                "dict[str, JsonValue]",
                state.model_dump(
                    mode="json", exclude={"campaign_id"} if self._campaign_id is None else set()
                ),
            ),
        )

    def _latest_state(self) -> DiffusionCampaignState | None:
        version = self._artifacts.next_version(self._project_id, self._state_type) - 1
        for index in range(version, 0, -1):
            artifact = self._artifacts.read(self._project_id, self._state_type, index)
            if artifact is not None and artifact.content.get("campaign_id") == self._campaign_id:
                return DiffusionCampaignState.model_validate(artifact.content)
        return None

    def _read_manifest(self, state: DiffusionCampaignState) -> DiffusionStageManifest:
        artifact = self._artifacts.read(
            self._project_id, self._manifest_type, state.manifest_version
        )
        if artifact is None or artifact.content_hash != state.manifest_hash:
            raise ValueError("diffusion stage manifest identity mismatch")
        manifest = DiffusionStageManifest.model_validate(artifact.content)
        if (
            manifest.request_hash != state.request_hash
            or manifest.stage is not state.stage
            or manifest.campaign_id != self._campaign_id
        ):
            raise ValueError("diffusion stage manifest does not match campaign state")
        return manifest


def _validate_tasks(stage: DiffusionStage, tasks: tuple[DiffusionTaskInput, ...]) -> None:
    if not tasks or len({task.task_id for task in tasks}) != len(tasks):
        raise ValueError("diffusion stage requires a nonempty set of unique tasks")
    if any(task.stage != stage.value for task in tasks):
        raise ValueError("task stage does not match the campaign stage")
    if stage is DiffusionStage.NPT_EQUILIBRATION and any(task.depends_on for task in tasks):
        raise ValueError("initial NPT tasks cannot depend on an unprepared task")
    if stage is DiffusionStage.PRODUCTION and any(not task.depends_on for task in tasks):
        raise ValueError("production tasks must preserve their fixed-cell dependencies")


def _request_hash(
    stage: DiffusionStage,
    bindings: DiffusionCampaignBindings,
    tasks: tuple[DiffusionTaskInput, ...],
    parent_manifest_hash: str | None,
    campaign_id: str | None = None,
) -> str:
    return content_hash(
        {
            **({"campaign_id": campaign_id} if campaign_id is not None else {}),
            "stage": stage.value,
            "bindings": bindings.model_dump(mode="json"),
            "tasks": [task.model_dump(mode="json") for task in tasks],
            "parent_manifest_hash": parent_manifest_hash,
        }
    )


def _outcome(state: DiffusionCampaignState) -> DiffusionPreparationOutcome:
    return DiffusionPreparationOutcome(
        campaign_id=state.campaign_id,
        stage=state.stage,
        manifest_version=state.manifest_version,
        manifest_hash=state.manifest_hash,
        task_ids=state.task_ids,
        parent_manifest_hash=state.parent_manifest_hash,
    )
