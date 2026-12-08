"""Deterministic, side-effect-free stage coordination for the R2SCAN campaign."""

from __future__ import annotations

from llm_materials.workflow.artifacts import ResearchArtifactStore, ResearchArtifactType

from .models import (
    GateDecision,
    R2ScanCampaignState,
    R2ScanStage,
    R2ScanStageResult,
)
from .registry import RemoteFunctionRegistry

STRUCTURE_CAPABILITY_ROUTES = {
    "mp_static": "llm_matgen.sources.mp.MPCollector",
    "gap20_carbon": "MatGenAdapter.review_trajectory",
    "solid_solution": "MatGenAdapter.generate:doping-chain",
    "reaction_64atom": "reference_frame+MatGenAdapter.generate:doping-chain",
    "bulk_seed_classification": "campaign_manifest_classification",
}

_NEXT_STAGE = {
    R2ScanStage.AUDIT_COMPLETE: R2ScanStage.STRUCTURE_CAPABILITY_REVIEW,
    R2ScanStage.STRUCTURE_CAPABILITY_REVIEW: R2ScanStage.STRUCTURE_GENERATION,
    R2ScanStage.STRUCTURE_FUNCTIONS_REVIEW: R2ScanStage.STRUCTURE_GENERATION,
    R2ScanStage.STRUCTURE_GENERATION: R2ScanStage.STRUCTURE_GATE,
    R2ScanStage.STRUCTURE_GATE: R2ScanStage.HEMC_SMOKE_REVIEW,
    R2ScanStage.HEMC_SMOKE_REVIEW: R2ScanStage.HEMC_SMOKE,
    R2ScanStage.HEMC_SMOKE: R2ScanStage.DPA_FUNCTION_REQUIRED,
    R2ScanStage.DPA_FUNCTION_REQUIRED: R2ScanStage.DPA_ENVIRONMENT_REVIEW,
    R2ScanStage.DPA_ENVIRONMENT_REVIEW: R2ScanStage.DPA_SMOKE_REVIEW,
    R2ScanStage.DPA_SMOKE_REVIEW: R2ScanStage.DPA_SMOKE,
    R2ScanStage.DPA_SMOKE: R2ScanStage.MD_MATRIX_REVIEW,
    R2ScanStage.MD_MATRIX_REVIEW: R2ScanStage.MD_PILOT_REVIEW,
    R2ScanStage.MD_PILOT_REVIEW: R2ScanStage.MD_PILOT,
    R2ScanStage.MD_PILOT: R2ScanStage.MD_10_PERCENT_REVIEW,
    R2ScanStage.MD_10_PERCENT_REVIEW: R2ScanStage.MD_10_PERCENT,
    R2ScanStage.MD_10_PERCENT: R2ScanStage.MD_90_PERCENT_REVIEW,
    R2ScanStage.MD_90_PERCENT_REVIEW: R2ScanStage.MD_90_PERCENT,
    R2ScanStage.MD_90_PERCENT: R2ScanStage.FILTER_AND_SELECT,
    R2ScanStage.FILTER_AND_SELECT: R2ScanStage.DELIVERY_AUDIT,
    R2ScanStage.DELIVERY_AUDIT: R2ScanStage.CANDIDATE_LIBRARY_COMPLETED,
    R2ScanStage.CANDIDATE_LIBRARY_COMPLETED: R2ScanStage.CANDIDATE_LIBRARY_COMPLETED,
}


class IllegalCampaignTransition(RuntimeError):
    """Raised when a stage result attempts to bypass the approved sequence."""


class R2ScanCampaignCoordinator:
    def __init__(
        self,
        store: ResearchArtifactStore,
        *,
        registry: RemoteFunctionRegistry,
        project_id: str,
    ) -> None:
        self._store = store
        self._registry = registry
        self._project_id = project_id

    def inspect(self) -> R2ScanCampaignState:
        next_version = self._store.next_version(
            self._project_id, ResearchArtifactType.CAMPAIGN_STATE
        )
        if next_version == 1:
            state = R2ScanCampaignState(
                project_id=self._project_id,
                campaign_version=1,
                current_stage=R2ScanStage.AUDIT_COMPLETE,
            )
        else:
            artifact = self._store.read(
                self._project_id,
                ResearchArtifactType.CAMPAIGN_STATE,
                next_version - 1,
            )
            if artifact is None:
                raise RuntimeError("campaign state snapshot is unavailable")
            state = R2ScanCampaignState.model_validate(artifact.content)
        registered = tuple(
            str(item["function_id"]) for item in self._registry.public_summary()
        )
        return state.model_copy(
            update={
                "registered_functions": registered,
                "missing_functions": (),
            }
        )

    def next_gate(self, state: R2ScanCampaignState) -> R2ScanStage:
        if state.project_id != self._project_id:
            raise ValueError("campaign state belongs to another project")
        return _NEXT_STAGE[state.current_stage]

    def record_result(self, result: R2ScanStageResult) -> R2ScanCampaignState:
        state = self.inspect()
        if result.manifest_hash in state.completed_stage_results:
            return state
        if result.stage is not state.current_stage:
            raise IllegalCampaignTransition(
                f"result stage {result.stage.value} does not match current stage "
                f"{state.current_stage.value}"
            )
        expected = _NEXT_STAGE[state.current_stage]
        if result.next_allowed_stage is not expected:
            raise IllegalCampaignTransition(
                f"cannot advance from {state.current_stage.value} to "
                f"{result.next_allowed_stage.value}"
            )

        next_stage = (
            state.current_stage
            if result.gate_decision is GateDecision.FAIL
            else result.next_allowed_stage
        )
        failed_attempts = tuple(
            dict.fromkeys((*state.failed_attempts, *result.attempt_ids))
        ) if result.failed_tasks else state.failed_attempts
        updated = state.model_copy(
            update={
                "campaign_version": state.campaign_version + 1,
                "current_stage": next_stage,
                "completed_stage_results": (
                    *state.completed_stage_results,
                    result.manifest_hash,
                ),
                "running_attempts": (),
                "failed_attempts": failed_attempts,
                "gate_results": {
                    **state.gate_results,
                    result.stage.value: result.gate_decision,
                },
            }
        )
        self._store.write_next(
            self._project_id,
            ResearchArtifactType.CAMPAIGN_STATE,
            updated.model_dump(mode="json"),
        )
        return updated
