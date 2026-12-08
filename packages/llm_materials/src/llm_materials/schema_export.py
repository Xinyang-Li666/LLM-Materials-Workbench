"""Export deterministic JSON Schema snapshots for public contracts."""

import argparse
import json
from pathlib import Path

from pydantic import BaseModel

from llm_materials.design.authorization import DesignAuthorization, DesignScopeEvidence

from .analysis.diffusion_arrhenius import ArrheniusPoint, ArrheniusResult
from .analysis.diffusion_models import (
    DiffusionAnalysisParameters,
    DiffusionEstimate,
    DiffusionQualificationSummary,
    DiffusionResult,
    MSDSeries,
    QualificationEvidence,
    TrajectoryContract,
)
from .analysis.diffusion_planning import DiffusionPlanAssessment, DiffusionSamplingPlan
from .analysis.diffusion_replicas import DiffusionReplicaPoint, DiffusionReplicaSummary
from .analysis.local_structure_models import LocalStructureAnalysisParameters
from .analysis.models import (
    AnalysisRecord,
    AnalysisRequest,
    QualityGateResult,
    ScientificClaim,
    UnitSystem,
)
from .analysis.transport_models import (
    TransportAnalysisParameters,
    TransportQualification,
    TransportSeriesContract,
)
from .campaigns.r2scan.models import R2ScanStageManifest, RemoteFunctionSpec
from .config.models import LocalConfig
from .contracts.decision import DecisionRecord
from .contracts.execution import ApprovalRecord
from .contracts.model import ModelUsageContract
from .contracts.research import ResearchContract, ResourceBudget
from .design import contracts as design_contracts
from .design.tabular_candidates import CandidateBatchV2, CandidateV2, PredictionAssessment
from .execution.collection import (
    CollectionRequest,
    ExecutionArtifactManifest,
    LocalSyncReceipt,
)
from .execution.models import (
    ExecutionAttempt,
    ExecutionProfile,
    ExecutionTask,
    ResourceRequest,
)
from .execution.strategy import ExecutionStrategyRequest
from .matgen.models import (
    ArtifactManifest,
    ArtifactRef,
    CheckReport,
    MatGenCapabilities,
    RevisionArtifact,
    RevisionImportRequest,
    StructureArtifact,
    StructureRequest,
    TrajectoryReviewRequest,
)
from .matgen.surface_gate import (
    CaseQuery,
    CaseRecord,
    HistoryDecision,
    SurfaceCandidate,
    SurfaceSelection,
)
from .potentials.dp import DPModelBinding
from .recipes.base import (
    DiffusionRecipeCard,
    ElasticRecipeCard,
    RecipeCard,
    ThermalConductivityRecipeCard,
    ViscosityRecipeCard,
)
from .recipes.diffusion import (
    CellHistorySample,
    DiffusionInputBundle,
    DiffusionParameters,
    DiffusionTaskInput,
    EquilibratedCellReceipt,
    FixedCellEquilibrationReceipt,
    ProductionQualification,
    ProductionQualityMetric,
    ReplicaInitialState,
)
from .recipes.elastic import ElasticInputBundle, ElasticParameters
from .recipes.render import CommonLammpsSettings, RenderedCommonInput, SimulationStatePoint
from .recipes.transport import (
    TransportCapabilityReceipt,
    TransportInputBundle,
    TransportParameters,
    TransportStageReceipt,
)
from .reporting.models import ReportClaim, ReportManifest
from .routing.co_research import (
    DiscussionPacket,
    HostInvocationEvidence,
    ResearchSynthesis,
    ScientificProposal,
)
from .routing.co_research_policy import CoResearchPolicy
from .routing.planning_client import FrozenPlanningArtifact
from .validation.capabilities import LammpsRuntimeProfile
from .validation.preflight import PreflightBinding, PreflightRequest, ValidationReport
from .validation.static import StaticValidationReport, StaticValidationRequest
from .workflow.approval_bundle import ApprovalBundleItem
from .workflow.diffusion_campaign import (
    DiffusionCampaignBindings,
    DiffusionCampaignState,
    DiffusionPreparationOutcome,
    DiffusionStageManifest,
)
from .workflow.diffusion_counts import DiffusionWorkloadCounts
from .workflow.diffusion_models import (
    DiffusionAnalysisPlan,
    DiffusionCase,
    DiffusionExecutionReceipt,
    DiffusionModelEvidence,
    DiffusionPreparationSnapshot,
    DiffusionQualificationWindow,
    DiffusionShortTestPackage,
    DiffusionStageResourceLimit,
)
from .workflow.events import WorkflowEvent
from .workflow.next_action import NextActionProposal, ProposalResult
from .workflow.research_authorization import ResearchAuthorization, SubmissionScopeEvidence
from .workflow.research_context import ResearchContext, ResearchContextUpdate
from .workflow.resume import AuthoritativeSessionData, SessionResumeSummary
from .workflow.views import OrchestrationResult

SCHEMAS: dict[str, type[BaseModel]] = {
    "routing/co-research-policy": CoResearchPolicy,
    "routing/host-invocation-evidence": HostInvocationEvidence,
    "routing/discussion-packet": DiscussionPacket,
    "routing/scientific-proposal": ScientificProposal,
    "routing/research-synthesis": ResearchSynthesis,
    "routing/frozen-planning-artifact": FrozenPlanningArtifact,
    "workflow/diffusion-analysis-plan": DiffusionAnalysisPlan,
    "workflow/diffusion-case": DiffusionCase,
    "workflow/diffusion-model-evidence": DiffusionModelEvidence,
    "workflow/diffusion-preparation-snapshot": DiffusionPreparationSnapshot,
    "workflow/diffusion-execution-receipt": DiffusionExecutionReceipt,
    "workflow/diffusion-qualification-window": DiffusionQualificationWindow,
    "workflow/diffusion-short-test-package": DiffusionShortTestPackage,
    "workflow/diffusion-stage-resource-limit": DiffusionStageResourceLimit,
    "workflow/diffusion-campaign-bindings": DiffusionCampaignBindings,
    "workflow/diffusion-campaign-state": DiffusionCampaignState,
    "workflow/diffusion-preparation-outcome": DiffusionPreparationOutcome,
    "workflow/diffusion-stage-manifest": DiffusionStageManifest,
    "workflow/diffusion-workload-counts": DiffusionWorkloadCounts,
    "workflow/approval-bundle-item": ApprovalBundleItem,
    "workflow/research-authorization": ResearchAuthorization,
    "workflow/submission-scope-evidence": SubmissionScopeEvidence,
    "execution-strategy": ExecutionStrategyRequest,
    "analysis/analysis-record": AnalysisRecord,
    "analysis/analysis-request": AnalysisRequest,
    "analysis/diffusion-analysis-parameters": DiffusionAnalysisParameters,
    "analysis/diffusion-qualification-evidence": QualificationEvidence,
    "analysis/diffusion-qualification-summary": DiffusionQualificationSummary,
    "analysis/diffusion-sampling-plan": DiffusionSamplingPlan,
    "analysis/diffusion-plan-assessment": DiffusionPlanAssessment,
    "analysis/diffusion-estimate": DiffusionEstimate,
    "analysis/diffusion-result": DiffusionResult,
    "analysis/diffusion-msd-series": MSDSeries,
    "analysis/diffusion-trajectory-contract": TrajectoryContract,
    "analysis/diffusion-arrhenius-point": ArrheniusPoint,
    "analysis/diffusion-arrhenius-result": ArrheniusResult,
    "analysis/diffusion-replica-point": DiffusionReplicaPoint,
    "analysis/diffusion-replica-summary": DiffusionReplicaSummary,
    "analysis/quality-gate-result": QualityGateResult,
    "analysis/scientific-claim": ScientificClaim,
    "analysis/unit-system": UnitSystem,
    "artifact-manifest": ArtifactManifest,
    "approval-record": ApprovalRecord,
    "artifact-ref": ArtifactRef,
    "check-report": CheckReport,
    "collection-request": CollectionRequest,
    "case-query": CaseQuery,
    "case-record": CaseRecord,
    "decision-record": DecisionRecord,
    "execution-attempt": ExecutionAttempt,
    "execution-artifact-manifest": ExecutionArtifactManifest,
    "execution-profile": ExecutionProfile,
    "execution-task": ExecutionTask,
    "matgen-capabilities": MatGenCapabilities,
    "local-sync-receipt": LocalSyncReceipt,
    "config/local-config-v1": LocalConfig,
    "model-usage-contract": ModelUsageContract,
    "potentials/dp-model-binding": DPModelBinding,
    "research-contract": ResearchContract,
    "resource-budget": ResourceBudget,
    "resource-request": ResourceRequest,
    "r2scan/remote-function": RemoteFunctionSpec,
    "r2scan/stage-manifest": R2ScanStageManifest,
    "revision-artifact": RevisionArtifact,
    "revision-import-request": RevisionImportRequest,
    "structure-request": StructureRequest,
    "structure-artifact": StructureArtifact,
    "trajectory-review-request": TrajectoryReviewRequest,
    "surface-candidate": SurfaceCandidate,
    "surface-selection": SurfaceSelection,
    "history-decision": HistoryDecision,
    "workflow-event": WorkflowEvent,
    "workflow/orchestration-result": OrchestrationResult,
    "next-action-proposal": NextActionProposal,
    "next-action-result": ProposalResult,
    "workflow/authoritative-session-data": AuthoritativeSessionData,
    "workflow/session-resume-summary": SessionResumeSummary,
    "workflow/research-context": ResearchContext,
    "workflow/research-context-update": ResearchContextUpdate,
    "reporting/report-claim": ReportClaim,
    "reporting/report-manifest": ReportManifest,
    "validation/static-validation-request": StaticValidationRequest,
    "validation/static-validation-report": StaticValidationReport,
    "validation/lammps-runtime-profile": LammpsRuntimeProfile,
    "validation/preflight-binding": PreflightBinding,
    "validation/preflight-request": PreflightRequest,
    "validation/validation-report": ValidationReport,
    "recipes/recipe-card": RecipeCard,
    "recipes/elastic-recipe-card": ElasticRecipeCard,
    "recipes/elastic-parameters": ElasticParameters,
    "recipes/elastic-input-bundle": ElasticInputBundle,
    "recipes/diffusion-recipe-card": DiffusionRecipeCard,
    "recipes/diffusion-parameters": DiffusionParameters,
    "recipes/diffusion-task-input": DiffusionTaskInput,
    "recipes/diffusion-input-bundle": DiffusionInputBundle,
    "recipes/replica-initial-state": ReplicaInitialState,
    "recipes/cell-history-sample": CellHistorySample,
    "recipes/equilibrated-cell-receipt": EquilibratedCellReceipt,
    "recipes/fixed-cell-equilibration-receipt": FixedCellEquilibrationReceipt,
    "recipes/production-quality-metric": ProductionQualityMetric,
    "recipes/production-qualification": ProductionQualification,
    "recipes/thermal-conductivity-recipe-card": ThermalConductivityRecipeCard,
    "recipes/common-lammps-settings": CommonLammpsSettings,
    "recipes/rendered-common-input": RenderedCommonInput,
    "recipes/simulation-state-point": SimulationStatePoint,
}


SCHEMAS.update(
    {
        "analysis/local-structure-analysis-parameters": LocalStructureAnalysisParameters,
        "recipes/viscosity-recipe-card": ViscosityRecipeCard,
        "recipes/transport-parameters": TransportParameters,
        "recipes/transport-input-bundle": TransportInputBundle,
        "recipes/transport-capability-receipt": TransportCapabilityReceipt,
        "recipes/transport-stage-receipt": TransportStageReceipt,
        "analysis/transport-analysis-parameters": TransportAnalysisParameters,
        "analysis/transport-series-contract": TransportSeriesContract,
        "analysis/transport-qualification": TransportQualification,
    }
)


SCHEMAS.update(
    {
        "design/" + name: getattr(design_contracts, name)
        for name in (
            "SiteSpec",
            "StopSpec",
            "ObservationRecord",
            "WorkerLimits",
            "ObjectiveSpec",
            "DesignTask",
            "TaskV2",
            "RepresentationSpec",
            "CompositionSpec",
            "NumericFeatureSpec",
            "ObjectiveSpecV2",
            "SourceDatum",
            "DesignRowV2",
            "DatasetSnapshotV2",
            "TabularRidgeSpec",
            "TabularWorkerRequest",
            "ProposalSpecV2",
            "DatasetRequest",
            "DatasetSnapshot",
            "DesignRow",
            "ModelBundle",
            "CandidateBatch",
            "Candidate",
            "ObservationBatch",
            "RoundRecord",
            "DesignRequest",
            "DesignResponse",
            "ModelSpec",
            "ProposalSpec",
            "SelectionSpec",
            "WorkerRequest",
            "WorkerResponse",
        )
    }
)


SCHEMAS.update(
    {
        "design/CandidateV2": CandidateV2,
        "design/CandidateBatchV2": CandidateBatchV2,
        "design/PredictionAssessment": PredictionAssessment,
    }
)

SCHEMAS.update(
    {"design/authorization": DesignAuthorization, "design/scope-evidence": DesignScopeEvidence}
)


def export_schemas(output_dir: Path) -> list[Path]:
    """Write stable, UTF-8 JSON Schema files and return their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, model in SCHEMAS.items():
        path = output_dir / f"{name}.schema.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(model.model_json_schema(), indent=2, sort_keys=True)
        path.write_text(f"{content}\n", encoding="utf-8")
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("schemas"))
    args = parser.parse_args()
    for path in export_schemas(args.output):
        print(path)


if __name__ == "__main__":
    main()
