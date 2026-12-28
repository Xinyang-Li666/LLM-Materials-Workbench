"""Production composition root for the Codex research workflow."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, cast

from pydantic import Field, JsonValue, ValidationError
from scientific_reasoning.clients.config import (
    OpenAICompatibleSettings,
    ProviderCapabilities,
)
from scientific_reasoning.clients.factory import build_model_router
from scientific_reasoning.models import PermissionLevel
from scientific_reasoning.routing import LLMOutput, OutputValidation, ScientificTask

from llm_materials.campaigns.r2scan.coordinator import (
    STRUCTURE_CAPABILITY_ROUTES,
    R2ScanCampaignCoordinator,
)
from llm_materials.campaigns.r2scan.registry import RemoteFunctionRegistry
from llm_materials.codex_bridge import IntentKind, UserIntent, WorkflowCodexBackend
from llm_materials.config import (
    ComponentBindingError,
    ConfigLoadError,
    LoadedLocalConfig,
    load_local_config,
    validate_llm_matgen_binding,
)
from llm_materials.config.components import assess_llm_matgen_lammps_export
from llm_materials.config.models import (
    LlmMode,
    ResearchCollaborationMode,
    resolve_collaboration_mode,
)
from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.contracts.execution import ApprovalStage
from llm_materials.design.capabilities import inspect_design_capabilities
from llm_materials.design.contracts import DesignRequest
from llm_materials.design.service import DesignService
from llm_materials.execution.collection import ExecutionArtifactManifest
from llm_materials.execution.strategy import ExecutionStrategyRequest
from llm_materials.knowledge.contracts import SciCrucibleRequest, canonical_sha256
from llm_materials.knowledge.scicrucible import (
    CapabilitySnapshot,
    SciCrucibleBinding,
    SciCrucibleClient,
    SciCrucibleParameterError,
    inspect_scicrucible,
    normalize_result,
    public_request_contracts,
    resolve_scicrucible_binding,
)
from llm_materials.knowledge.tool_context import ToolCard, ToolDecisionContext, build_tool_context
from llm_materials.matgen.capabilities import describe_capabilities
from llm_materials.matgen.operations import StructureOperationService
from llm_materials.routing.co_research_policy import CoResearchPolicy
from llm_materials.routing.codex_policy import CodexModelPolicy
from llm_materials.routing.dispatch import _atomic_json
from llm_materials.routing.host_bridge import CoResearchHostBridge
from llm_materials.routing.planning_artifact import CodexArtifactPlanningSteps
from llm_materials.routing.session_identity import CodexSessionIdentityReader
from llm_materials.storage.event_store import EventStore
from llm_materials.storage.layout import StorageLayout
from llm_materials.validation.preflight import PreflightStatus, ValidationReport
from llm_materials.workflow.approval import content_hash
from llm_materials.workflow.artifacts import (
    ResearchArtifact,
    ResearchArtifactStore,
    ResearchArtifactType,
)
from llm_materials.workflow.discussion import (
    DesignReviewSubmission,
    DiscussionState,
    DiscussionStore,
    PlannedArtifact,
    ResearchDimension,
    RoutedPlanningSteps,
    assess_discussion,
)
from llm_materials.workflow.elastic_campaign import (
    ElasticBindingSet,
    ElasticCampaignCoordinator,
    ElasticPreparedAttempt,
    ElasticReferenceQualification,
    ElasticReferenceStructure,
)
from llm_materials.workflow.events import EventType, make_event
from llm_materials.workflow.execution_runtime import ApprovedExecutionRuntime
from llm_materials.workflow.orchestration import CapabilityUnavailable
from llm_materials.workflow.research_authorization import (
    ResearchAuthorizationService,
    ResearchExecutionContext,
    SubmissionScopeEvidence,
)
from llm_materials.workflow.research_context import ResearchContext, ResearchContextService
from llm_materials.workflow.service import WorkflowService
from llm_materials.workflow.states import TRANSITIONS, InvalidTransition, WorkflowPhase
from llm_materials.workflow.web_evidence import WebEvidencePacket, WebEvidenceStore


class RuntimeSettings(StrictContract):
    data_root: Path
    knowledge_roots: tuple[Path, ...] = ()
    model_config_ref: str = "env://LLM_MC_LLM_*"
    execution_profile_ref: str | None = None
    config_path: Path | None = None
    project_root: Path | None = None


class ConfigurationRequired(RuntimeError):
    code = "CONFIGURATION_REQUIRED"


class ElasticPreflightReceipt(StrictContract):
    task_id: NonEmptyStr
    report_id: Sha256Hex
    status: Literal["passed"]
    input_hash: Sha256Hex
    model_hash: Sha256Hex
    profile_hash: Sha256Hex
    evidence_refs: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]

    @classmethod
    def from_report(
        cls,
        report: ValidationReport,
        *,
        task_id: str,
        input_hash: str,
        profile_hash: str,
    ) -> ElasticPreflightReceipt:
        if (
            report.status is not PreflightStatus.PASSED
            or not report.permits_production_submission
            or report.failure_codes
        ):
            raise ValueError("only a passed dynamic preflight can authorize production")
        if report.binding.source_input_hash != input_hash:
            raise ValueError("preflight source input does not match production input")
        return cls(
            task_id=task_id,
            report_id=report.report_id,
            status="passed",
            input_hash=input_hash,
            model_hash=report.binding.model_hash,
            profile_hash=profile_hash,
            evidence_refs=report.evidence_refs,
        )


class PlanningSteps(Protocol):
    def generate_design(
        self, state: DiscussionState, permission_level: PermissionLevel
    ) -> PlannedArtifact: ...

    def generate_plan(
        self,
        design: ResearchArtifact,
        *,
        design_approved: bool,
        permission_level: PermissionLevel,
    ) -> PlannedArtifact: ...


PlanningFactory = Callable[[ResearchArtifactStore], PlanningSteps]


@dataclass(frozen=True)
class RuntimeOverrides:
    planning_factory: PlanningFactory | None = None
    phase_operations: Mapping[WorkflowPhase, Callable[[UserIntent], object]] | None = None
    research_execution_context: Callable[[str], ResearchExecutionContext] | None = None


class _JsonValidator:
    def validate(self, task: ScientificTask, output: LLMOutput) -> OutputValidation:
        del task
        try:
            json.loads(output.content)
        except (TypeError, ValueError):
            return OutputValidation(valid=False, failure_codes=("INVALID_JSON",))
        return OutputValidation(valid=True, failure_codes=())


class _RuntimeOperations:
    def __init__(
        self,
        workflow: WorkflowService,
        artifacts: ResearchArtifactStore,
        discussions: DiscussionStore,
        web_evidence: WebEvidenceStore,
        layout: StorageLayout,
        planning_factory: PlanningFactory,
        phase_operations: Mapping[WorkflowPhase, Callable[[UserIntent], object]] | None = None,
        research_execution_context: Callable[[str], ResearchExecutionContext] | None = None,
        research_contexts: ResearchContextService | None = None,
        collaboration_default: ResearchCollaborationMode = ResearchCollaborationMode.COLLABORATIVE,
    ) -> None:
        self.workflow = workflow
        self.artifacts = artifacts
        self.discussions = discussions
        self.web_evidence = web_evidence
        self.layout = layout
        self._planning_factory = planning_factory
        self._planning: PlanningSteps | None = None
        self._phase_operations = dict(phase_operations or {})
        self._research_execution_context = research_execution_context
        self.research_contexts = research_contexts
        self.collaboration_default = collaboration_default

    @property
    def planning(self) -> PlanningSteps:
        if self._planning is None:
            self._planning = self._planning_factory(self.artifacts)
        return self._planning

    def discuss(self, intent: UserIntent) -> object:
        if intent.message is None:
            raise ValueError("discuss intent requires a message")
        self.workflow.status(intent.project_id)
        previous = self.discussions.read(intent.project_id)
        facts = dict(previous.confirmed_facts) if previous is not None else {}
        raw_facts = intent.payload.get("confirmed_facts", {})
        if not isinstance(raw_facts, dict):
            raise ValueError("confirmed_facts must be an object")
        for raw_dimension, raw_value in raw_facts.items():
            dimension = ResearchDimension(str(raw_dimension))
            if not isinstance(raw_value, str) or not raw_value.strip():
                raise ValueError(f"confirmed fact is empty: {dimension.value}")
            facts[dimension] = raw_value.strip()

        candidate = DiscussionState(
            project_id=intent.project_id,
            user_messages=(
                *(previous.user_messages if previous is not None else ()),
                intent.message,
            ),
            confirmed_facts=facts,
            assumptions=_strings(intent.payload.get("assumptions"), previous, "assumptions"),
            open_questions=(),
            evidence_requests=_strings(
                intent.payload.get("evidence_requests"), previous, "evidence_requests"
            ),
            asked_dimensions=previous.asked_dimensions if previous is not None else (),
        )
        assessment = assess_discussion(candidate)
        questions = tuple(item.question for item in assessment.questions)
        asked = candidate.asked_dimensions
        if assessment.questions:
            asked = tuple(dict.fromkeys((*asked, assessment.questions[0].dimension)))
        state = candidate.model_copy(
            update={"open_questions": questions, "asked_dimensions": asked}
        )
        self.discussions.write(state)
        if not assessment.ready_for_design:
            return {
                "phase": self.workflow.status(intent.project_id).phase.value,
                "ready_for_design": False,
                "unresolved_questions": list(questions),
            }

        planned = self.planning.generate_design(state, PermissionLevel.L1)
        self._append_draft(planned, EventType.DESIGN_DRAFTED)
        return self._planned_result(planned, WorkflowPhase.DESIGN_REVIEW)

    def submit_design_for_review(self, intent: UserIntent) -> object:
        submission = DesignReviewSubmission.model_validate(intent.payload)
        assert intent.actor is not None
        return self.workflow.submit_next_design(
            intent.project_id, intent.actor, submission.expected_revision,
            submission.draft.model_dump(mode="json"),
            replaces=submission.replaces.model_dump(mode="json") if submission.replaces else None,
            reopen_approved=(submission.reopen_approved.model_dump(mode="json")
                             if submission.reopen_approved else None),
        )

    def advance(self, intent: UserIntent) -> object:
        state = self.workflow.status(intent.project_id)
        if "prepared_plan" in intent.payload or "modeling_plan" in intent.payload:
            return self._advance_prepared_plan(intent, state)
        if state.phase is WorkflowPhase.DRAFT:
            discussion = self.discussions.read(intent.project_id)
            if discussion is not None and assess_discussion(discussion).ready_for_design:
                planned = self.planning.generate_design(discussion, PermissionLevel.L1)
                self._append_draft(planned, EventType.DESIGN_DRAFTED)
                return self._planned_result(planned, WorkflowPhase.DESIGN_REVIEW)
        if state.phase is WorkflowPhase.DESIGN_APPROVED:
            approval = self.workflow.current_approval(intent.project_id, stage=ApprovalStage.DESIGN)
            assert approval is not None
            design = self.artifacts.read(
                intent.project_id,
                ResearchArtifactType.DESIGN,
                approval.artifact_version,
            )
            if design is None or design.content_hash != approval.artifact_hash:
                raise RuntimeError("approved design artifact is unavailable")
            planned = self.planning.generate_plan(
                design,
                design_approved=True,
                permission_level=PermissionLevel.L1,
            )
            self._append_draft(planned, EventType.PLAN_DRAFTED)
            return self._planned_result(planned, WorkflowPhase.PLAN_REVIEW)
        operation = self._phase_operations.get(state.phase)
        if operation is not None:
            return operation(intent)
        if state.phase is WorkflowPhase.PREPARING:
            prepared_package_status = self._prepare_execution_package(intent.project_id)
            if prepared_package_status is not None:
                return prepared_package_status
            diffusion_status = self._prepare_diffusion_stage(intent.project_id)
            if diffusion_status is not None:
                return diffusion_status
        if state.phase is WorkflowPhase.READY:
            prepared_package_status = self._prepare_execution_package(intent.project_id)
            if prepared_package_status is not None:
                return prepared_package_status
            diffusion_status = self._prepare_diffusion_stage(intent.project_id)
            if diffusion_status is not None:
                return diffusion_status
            campaign_status = self._r2scan_campaign_status(intent.project_id)
            if campaign_status is not None:
                return campaign_status
            transport_status = self._prepare_transport_stage(intent.project_id)
            if transport_status is not None:
                return transport_status
            elastic_status = self._prepare_elastic_reference_stage(intent.project_id)
            if elastic_status is not None:
                return elastic_status
            raise CapabilityUnavailable(
                "preparation adapter is not connected to the production runtime"
            )
        if state.phase in {
            WorkflowPhase.READY_TO_SUBMIT,
            WorkflowPhase.EXECUTING,
            WorkflowPhase.EXECUTION_COMPLETED,
            WorkflowPhase.ANALYZING,
            WorkflowPhase.REASONING,
            WorkflowPhase.REPORTING,
        }:
            execution_status = self._execution_status(intent.project_id)
            review = {}
            if state.phase is WorkflowPhase.EXECUTION_COMPLETED:
                if execution_status is not None:
                    review = self._execution_review_payload(intent.project_id, execution_status)
                if "host_handoff" not in review:
                    prepared_package_status = self._prepare_execution_package(intent.project_id)
                    if prepared_package_status is not None:
                        return prepared_package_status
                    diffusion_status = self._prepare_diffusion_stage(intent.project_id)
                    if diffusion_status is not None:
                        return diffusion_status
                    transport_status = self._prepare_transport_stage(intent.project_id)
                    if transport_status is not None:
                        return transport_status
            if state.phase is not WorkflowPhase.READY_TO_SUBMIT and execution_status is not None:
                return {
                    "phase": state.phase.value,
                    "paused": True,
                    **self._execution_status_payload(execution_status),
                    **review,
                }
            raise CapabilityUnavailable(
                f"runtime adapter is not connected for phase {state.phase.value}"
            )
        return {
            "phase": state.phase.value,
            "paused": True,
            "next_safe_actions": ["resume from authoritative project state"],
        }

    def _prepare_execution_package(self, project_id: str) -> dict[str, object] | None:
        from llm_materials.workflow.prepared_package import freeze_prepared_execution_package

        return freeze_prepared_execution_package(
            self.workflow,
            self.artifacts,
            self.workflow.event_store.layout,
            project_id,
            scopes=ResearchAuthorizationService(self.workflow, self._research_execution_context),
        )

    def _r2scan_campaign_status(self, project_id: str) -> dict[str, object] | None:
        approval = self.workflow.current_approval(project_id, ApprovalStage.DESIGN)
        if approval is None:
            return None
        design = self.artifacts.read(
            project_id,
            ResearchArtifactType.DESIGN,
            approval.artifact_version,
        )
        if design is None or design.content_hash != approval.artifact_hash:
            raise RuntimeError("approved design artifact is unavailable")
        if design.content.get("campaign_kind") != "r2scan_candidate_library":
            return None

        registry = RemoteFunctionRegistry(self.artifacts, project_id=project_id)
        coordinator = R2ScanCampaignCoordinator(
            self.artifacts,
            registry=registry,
            project_id=project_id,
        )
        state = coordinator.inspect()
        next_stage = coordinator.next_gate(state)
        result: dict[str, object] = {
            "phase": WorkflowPhase.READY.value,
            "paused": True,
            "pause_code": "HUMAN_REVIEW_REQUIRED",
            "campaign_kind": "r2scan_candidate_library",
            "campaign_version": state.campaign_version,
            "campaign_stage": state.current_stage.value,
            "next_stage": next_stage.value,
            "registered_functions": list(state.registered_functions),
            "missing_functions": list(state.missing_functions),
            "structure_capability_routes": STRUCTURE_CAPABILITY_ROUTES,
            "next_safe_actions": [
                "review LLM-MatGen structure-generation request manifest",
                "request explicit approval before generating structures",
            ],
        }
        execution_status = self._execution_status(project_id)
        if execution_status is not None:
            result.update(self._execution_status_payload(execution_status))
        return result

    @classmethod
    def _execution_status_payload(cls, execution_status: dict[str, object]) -> dict[str, object]:
        phase = str(execution_status["phase"])
        if (phase == "executing" and execution_status.get("total_count")
                and execution_status.get("unsubmitted_count") == execution_status["total_count"]
                and not execution_status.get("active_count") and not execution_status.get("needs_attention_count")):
            phase = "submission_blocked" if execution_status.get("trial_block") else "pending_submission"
            execution_status = dict(execution_status, phase=phase)
        actions = {
            "pending_submission": ["check approval, available slots and submission intent"],
            "submission_blocked": ["check submission guard before resuming"],
            "executing": ["continue scheduled monitoring"],
            "needs_attention": ["reconcile uncertain scheduler state"],
            "scheduler_complete_with_failures": [
                "review recorded failures and request any retry explicitly"
            ],
            "scheduler_complete_awaiting_output_validation": [
                "collect and validate expected outputs"
            ],
            "output_complete_awaiting_scientific_acceptance": ["perform scientific acceptance"],
            "scientifically_accepted": ["continue the next approved stage"],
        }
        pause_codes = {
            "pending_submission": "PENDING_SUBMISSION",
            "submission_blocked": "SUBMISSION_BLOCKED",
            "executing": "EXECUTION_IN_PROGRESS",
            "needs_attention": "EXECUTION_NEEDS_ATTENTION",
            "scheduler_complete_with_failures": "USER_DECISION_REQUIRED",
            "scheduler_complete_awaiting_output_validation": "OUTPUT_VALIDATION_REQUIRED",
            "output_complete_awaiting_scientific_acceptance": "SCIENTIFIC_REVIEW_REQUIRED",
            "scientifically_accepted": "NEXT_STAGE_READY",
        }
        if phase == "executing" and execution_status.get("trial_block"):
            pause_codes[phase] = "REFILL_BLOCKED"
            actions[phase] = ["monitor submitted tasks and check the refill guard"]
        return {
            "execution_status": execution_status,
            **cls._execution_status_dimensions(phase),
            "pause_code": pause_codes[phase],
            "next_safe_actions": actions[phase],
        }

    @staticmethod
    def _execution_status_dimensions(phase: str) -> dict[str, str]:
        scheduler = {
            "pending_submission": "pending_submission",
            "submission_blocked": "submission_blocked",
            "executing": "in_progress",
            "needs_attention": "needs_attention",
            "scheduler_complete_with_failures": "failed",
        }.get(phase, "completed")
        output = (
            "complete"
            if phase
            in {
                "output_complete_awaiting_scientific_acceptance",
                "scientifically_accepted",
            }
            else "not_complete"
        )
        scientific = {
            "output_complete_awaiting_scientific_acceptance": "awaiting_review",
            "scientifically_accepted": "accepted",
        }.get(phase, "not_accepted")
        return {
            "scheduler_status": scheduler,
            "output_status": output,
            "scientific_status": scientific,
        }

    def _prepare_diffusion_stage(self, project_id: str) -> dict[str, object] | None:
        from llm_materials.workflow.diffusion_freeze import freeze_prepared_diffusion_stage

        approval = self.workflow.current_approval(project_id, ApprovalStage.DESIGN)
        if approval is None:
            return None
        design = self.artifacts.read(
            project_id, ResearchArtifactType.DESIGN, approval.artifact_version
        )
        if design is None or design.content_hash != approval.artifact_hash:
            raise RuntimeError("approved design artifact is unavailable")
        if design.content.get("campaign_kind") != "atomic_self_diffusion":
            return None
        return freeze_prepared_diffusion_stage(
            self.workflow,
            self.artifacts,
            self.layout,
            project_id,
            scopes=ResearchAuthorizationService(self.workflow, self._research_execution_context),
        )

    def _prepare_transport_stage(self, project_id: str) -> dict[str, object] | None:
        from llm_materials.workflow.transport_steps import freeze_prepared_transport_stage

        approval = self.workflow.current_approval(project_id, ApprovalStage.DESIGN)
        if approval is None:
            return None
        design = self.artifacts.read(
            project_id, ResearchArtifactType.DESIGN, approval.artifact_version
        )
        if design is None or design.content_hash != approval.artifact_hash:
            raise RuntimeError("approved design artifact is unavailable")
        if design.content.get("campaign_kind") != "green_kubo_transport":
            return None
        return freeze_prepared_transport_stage(
            self.workflow, self.artifacts, self.layout, project_id
        )

    def _prepare_elastic_reference_stage(self, project_id: str) -> dict[str, object] | None:
        approval = self.workflow.current_approval(project_id, ApprovalStage.DESIGN)
        if approval is None:
            return None
        design = self.artifacts.read(
            project_id,
            ResearchArtifactType.DESIGN,
            approval.artifact_version,
        )
        if design is None or design.content_hash != approval.artifact_hash:
            raise RuntimeError("approved design artifact is unavailable")
        searchable = " ".join(
            str(design.content.get(key, "")) for key in ("campaign_kind", "objective", "property")
        ).lower()
        if "elastic" not in searchable and "弹性" not in searchable:
            return None

        snapshot_path = self.layout.project_dir(project_id) / "elastic-preparation.json"
        if not snapshot_path.is_file():
            raise CapabilityUnavailable(
                "ELASTIC_PREPARATION_SNAPSHOT_REQUIRED: run the approved MP, static, "
                "and preflight preparation before freezing the reference manifest"
            )
        try:
            raw = json.loads(snapshot_path.read_text(encoding="utf-8"))
            structures = tuple(
                ElasticReferenceStructure.model_validate(item) for item in raw["structures"]
            )
            bindings = ElasticBindingSet.model_validate(raw["bindings"])
            qualification = ElasticReferenceQualification.model_validate(
                raw.get("reference_qualification", {})
            )
            attempts = {
                item.task_id: item
                for item in (
                    ElasticPreparedAttempt.model_validate(value) for value in raw["attempts"]
                )
            }
            receipt_items = tuple(
                ElasticPreflightReceipt.model_validate(value) for value in raw["preflight_receipts"]
            )
            receipts = {item.task_id: item for item in receipt_items}
            if len(receipts) != len(receipt_items) or set(receipts) != set(attempts):
                raise ValueError("preflight receipts do not match prepared tasks")
            for task_id, attempt in attempts.items():
                receipt = receipts[task_id]
                if (
                    receipt.report_id != attempt.preflight_hash
                    or receipt.input_hash != (attempt.execution_input_hash or attempt.input_hash)
                    or receipt.model_hash != bindings.potential_hash
                    or receipt.profile_hash != bindings.profile_hash
                ):
                    raise ValueError("preflight receipt changed after preparation")
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
            raise CapabilityUnavailable(
                "ELASTIC_PREPARATION_SNAPSHOT_INVALID_OR_PREFLIGHT_NOT_PASSED"
            ) from exc

        state = self.workflow.status(project_id)
        started = make_event(
            project_id,
            state.revision + 1,
            EventType.PREPARATION_STARTED,
            "elastic-production-adapter",
            {},
            previous_hash=state.last_event_hash,
        )
        self.workflow.event_store.append(started, expected_revision=state.revision)
        coordinator = ElasticCampaignCoordinator(
            self.artifacts,
            project_id=project_id,
            prepare_attempt=lambda task: attempts[task.task_id],
            execution_strategy=(
                ExecutionStrategyRequest.model_validate(raw["execution_strategy"])
                if raw.get("execution_strategy") is not None
                else None
            ),
        )
        try:
            outcome = coordinator.prepare_reference_stage(
                structures, bindings, qualification=qualification
            )
        except KeyError as exc:
            raise CapabilityUnavailable("ELASTIC_PREPARATION_SNAPSHOT_MISSING_ATTEMPT") from exc
        state = self.workflow.status(project_id)
        ready = make_event(
            project_id,
            state.revision + 1,
            EventType.SUBMISSION_PACKAGE_READY,
            "elastic-production-adapter",
            {
                "pending_approval": {
                    "artifact_type": ResearchArtifactType.SUBMISSION.value,
                    "artifact_version": outcome.manifest_version,
                    "artifact_hash": outcome.manifest_hash,
                    "proposed_action": "approve reference-relax submission",
                }
            },
            previous_hash=state.last_event_hash,
        )
        self.workflow.event_store.append(ready, expected_revision=state.revision)
        return {
            "phase": WorkflowPhase.SUBMISSION_REVIEW.value,
            "paused": True,
            "pause_code": "APPROVAL_REQUIRED",
            "campaign_kind": "elastic",
            "stage": outcome.stage.value,
            "manifest_version": outcome.manifest_version,
            "manifest_hash": outcome.manifest_hash,
            "task_ids": list(outcome.task_ids),
            "submitted_count": 0,
        }

    def _execution_status(
        self, project_id: str, *, manifest_version: int | None = None
    ) -> dict[str, object] | None:
        name = (
            "execution-status.json"
            if manifest_version is None
            else f"execution-status-{manifest_version}.json"
        )
        path = self.layout.project_dir(project_id) / name
        if not path.is_file():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("execution status snapshot is unreadable") from exc
        phases = {
            "pending_submission", "submission_blocked",
            "executing",
            "needs_attention",
            "scheduler_complete_with_failures",
            "scheduler_complete_awaiting_output_validation",
            "output_complete_awaiting_scientific_acceptance",
            "scientifically_accepted",
        }
        if not isinstance(value, dict) or value.get("phase") not in phases:
            raise RuntimeError("execution status snapshot has an invalid phase")
        names = (
            "total_count",
            "active_count",
            "unsubmitted_count",
            "scheduler_success_count",
            "scheduler_failure_count",
            "needs_attention_count",
            "output_complete_count",
            "scientifically_accepted_count",
        )
        if any(
            not isinstance(value.get(name), int) or isinstance(value[name], bool) or value[name] < 0
            for name in names
        ):
            raise RuntimeError("execution status snapshot has invalid counts")
        total = value["total_count"]
        success = value["scheduler_success_count"]
        failures = value["scheduler_failure_count"]
        output = value["output_complete_count"]
        accepted = value["scientifically_accepted_count"]
        active = value["active_count"]
        unsubmitted = value["unsubmitted_count"]
        if (
            total < 1
            or success + failures > total
            or not 0 <= accepted <= output <= total
            or active + unsubmitted + success + failures > total
        ):
            raise RuntimeError("execution status snapshot counts are inconsistent")
        phase = value["phase"]
        if phase in {"pending_submission", "submission_blocked"} and (
            not unsubmitted or active or value["needs_attention_count"]
            or (phase == "submission_blocked" and not (value.get("trial_block") and value.get("refill_paused")))
        ):
            raise RuntimeError("submission phase contradicts counts or reason")
        if (
            (
                phase == "scientifically_accepted"
                and (success != total or output != total or accepted != total)
            )
            or (
                phase == "output_complete_awaiting_scientific_acceptance"
                and (success != total or output != total or accepted == total)
            )
            or (
                phase == "scheduler_complete_awaiting_output_validation"
                and (success != total or output == total)
            )
        ):
            raise RuntimeError("execution status snapshot phase contradicts counts")
        return {str(key): item for key, item in value.items()}

    def _execution_review_payload(
        self,
        project_id: str,
        status: dict[str, Any],
        *,
        submission_hash: str | None = None,
        manifest_version: int | None = None,
    ) -> dict[str, Any]:
        """Rebuild the host handoff from the approved batch and its immutable receipts."""
        if status["phase"] != "output_complete_awaiting_scientific_acceptance":
            return {}
        state = self.workflow.status(project_id)
        if state.phase is not WorkflowPhase.EXECUTION_COMPLETED:
            return {}
        approval = self.workflow.current_approval(project_id, ApprovalStage.SUBMISSION)
        if approval is None:
            return {}

        artifacts = self.workflow.artifacts
        submission = artifacts.read(
            project_id,
            ResearchArtifactType.SUBMISSION,
            manifest_version or approval.artifact_version,
        )
        if submission is None:
            raise ValueError("approved submission manifest is unavailable")
        if submission_hash is not None and submission_hash != submission.content_hash:
            return {}
        if submission.version == approval.artifact_version:
            if submission.content_hash != approval.artifact_hash:
                raise ValueError("approved submission manifest is unavailable")
        else:
            from llm_materials.workflow import additional_batches

            if (
                submission_hash is None
                or submission.content.get("additional_batch", {}).get("parent_manifest_hash")
                != approval.artifact_hash
                or additional_batches.decisions(self.workflow, project_id)
                .get(submission_hash, {})
                .get("state")
                != "approved"
            ):
                return {}
        if (
            "execution_strategy" not in submission.content
            or submission.content.get("campaign_kind") == "md_environment_preflight"
        ):
            return {}
        attempts = {
            item["attempt_id"]
            for item in cast(list[dict[str, str]], submission.content.get("attempts", []))
        }
        if not attempts or len(attempts) != status["output_complete_count"]:
            return {}

        def reference(artifact: ResearchArtifact) -> dict[str, Any]:
            return {
                "version": artifact.version,
                "content_hash": artifact.content_hash,
                "relative_path": artifact.path.relative_to(
                    self.layout.project_dir(project_id)
                ).as_posix(),
            }

        collections: dict[str, dict[str, Any]] = {}
        kind = ResearchArtifactType.EXECUTION_COLLECTION
        for version in range(1, artifacts.next_version(project_id, kind)):
            receipt = artifacts.read(project_id, kind, version)
            if (
                receipt is None
                or receipt.content.get("submission_hash") != submission.content_hash
                or receipt.content.get("diagnostics_only")
            ):
                continue
            archive = ExecutionArtifactManifest.model_validate(receipt.content["archive"])
            if archive.archive_completed and archive.attempt_id in attempts:
                collections[archive.attempt_id] = {
                    "attempt_id": archive.attempt_id,
                    **reference(receipt),
                }
        if collections.keys() != attempts:
            return {}

        def batch_is_current() -> bool:
            return (
                self.workflow.status(project_id).revision == state.revision
                and self.workflow.current_approval(project_id, ApprovalStage.SUBMISSION) == approval
            )

        completion_kind = ResearchArtifactType.STAGE_COMPLETION
        for version in range(1, artifacts.next_version(project_id, completion_kind)):
            accepted = artifacts.read(project_id, completion_kind, version)
            if accepted is None or accepted.content.get("manifest_hash") != submission.content_hash:
                continue
            check = artifacts.read_latest_check(project_id, str(accepted.content["check_id"]))
            if (
                check is not None
                and check.status == "passed"
                and check.dependency_hashes.get("manifest") == submission.content_hash
                and check.dependency_hashes.get("outputs")
                == content_hash(accepted.content["outputs"])
            ):
                if not batch_is_current():
                    return {}
                accepted_status = {
                    **status,
                    "phase": "scientifically_accepted",
                    "scientifically_accepted_count": len(attempts),
                }
                return {
                    **self._execution_status_payload(accepted_status),
                    "stage_completion": reference(accepted),
                }

        lineage = self.workflow._approval_lineage(project_id)
        approved_input: dict[str, ResearchArtifact] = {}
        for stage, artifact_type in (
            (ApprovalStage.DESIGN, ResearchArtifactType.DESIGN),
            (ApprovalStage.PLAN, ResearchArtifactType.PLAN),
        ):
            approved = lineage.get(stage)
            artifact = (
                artifacts.read(project_id, artifact_type, approved.artifact_version)
                if approved is not None
                else None
            )
            if (
                artifact is None
                or approved is None
                or artifact.content_hash != approved.artifact_hash
            ):
                raise ValueError(f"approved {artifact_type.value} is unavailable")
            approved_input[artifact_type.value] = artifact
        context_kind = ResearchArtifactType.RESEARCH_CONTEXT
        context_version = artifacts.next_version(project_id, context_kind) - 1
        context = (
            artifacts.read(project_id, context_kind, context_version) if context_version else None
        )
        if not batch_is_current():
            return {}
        design = approved_input["design"]
        return {
            "host_handoff": {
                "kind": "execution_result_review",
                "project_id": project_id,
                "project_revision": state.revision,
                "phase": state.phase.value,
                "objective": design.content.get("objective") or design.content.get("goal"),
                "stop_conditions": design.content.get("stop_conditions", []),
                "approved_design": reference(design),
                "approved_plan": reference(approved_input["plan"]),
                "approved_submission": reference(submission),
                "research_context": reference(context) if context is not None else None,
                "collection_receipts": [collections[attempt] for attempt in sorted(collections)],
                "next_action": (
                    "Review the collected outputs against the approved research goal and plan; "
                    "use the existing acceptance and continuation actions within current authority."
                ),
            }
        }

    def resume(self, intent: UserIntent) -> dict[str, Any]:
        state = self.workflow.status(intent.project_id)
        discussion = self.discussions.read(intent.project_id)
        research_artifact = (
            self.research_contexts.read(intent.project_id)
            if self.research_contexts is not None
            else None
        )
        research_content = (
            ResearchContext.model_validate(research_artifact.content)
            if research_artifact is not None
            else None
        )
        mode = resolve_collaboration_mode(
            self.collaboration_default,
            research_content.collaboration_mode if research_content is not None else None,
        )
        return {
            "project_id": state.project_id,
            "revision": state.revision,
            "phase": state.phase.value,
            "unresolved_questions": (
                list(discussion.open_questions) if discussion is not None else []
            ),
            "research_context": (
                {
                    "version": research_artifact.version,
                    "artifact_ref": (
                        f"artifact://{intent.project_id}/research_context/"
                        f"v{research_artifact.version:04d}#{research_artifact.content_hash}"
                    ),
                    "context": research_content.model_dump(mode="json"),
                }
                if research_artifact is not None and research_content is not None
                else None
            ),
            "effective_collaboration_mode": mode.value,
        }

    def update_research_context(self, intent: UserIntent) -> object:
        if self.research_contexts is None:
            raise RuntimeError("RESEARCH_CONTEXT_UNAVAILABLE")
        raw_context = intent.payload.get("context")
        expected_version = intent.payload.get("expected_version")
        if (
            not isinstance(expected_version, int)
            or isinstance(expected_version, bool)
            or expected_version < 0
        ):
            raise ValueError("expected_version must be a nonnegative integer")
        context = ResearchContext.model_validate(raw_context)
        result = self.research_contexts.update(
            intent.project_id, context, expected_version=expected_version
        )
        artifact = result.artifact
        return {
            "version": artifact.version,
            "content_hash": artifact.content_hash,
            "artifact_ref": (
                f"artifact://{intent.project_id}/research_context/"
                f"v{artifact.version:04d}#{artifact.content_hash}"
            ),
            "mirror_status": result.mirror_status,
            "effective_collaboration_mode": resolve_collaboration_mode(
                self.collaboration_default, context.collaboration_mode
            ).value,
        }

    def add_web_evidence(self, intent: UserIntent) -> object:
        self.workflow.status(intent.project_id)
        packet = WebEvidencePacket.model_validate(intent.payload)
        stored = self.web_evidence.add(intent.project_id, packet)
        return {
            "evidence_id": stored.packet.evidence_id,
            "version": stored.version,
            "content_hash": stored.packet.content_hash,
        }

    def _advance_prepared_plan(self, intent: UserIntent, state) -> dict[str, object]:
        from llm_materials.workflow.prepared_package import (
            ModelingPlanReview,
            PreparedPlanReview,
            modeling_plan_draft,
            prepared_plan_draft,
        )

        local = "modeling_plan" in intent.payload
        if local and "prepared_plan" in intent.payload:
            raise ValueError("choose one plan review path")
        request = (
            ModelingPlanReview.model_validate(intent.payload["modeling_plan"])
            if local
            else PreparedPlanReview.model_validate(intent.payload["prepared_plan"])
        )
        replacement = not local and state.phase is WorkflowPhase.READY
        if (
            state.phase is not WorkflowPhase.DESIGN_APPROVED and not replacement
        ) or state.revision != request.expected_revision:
            raise InvalidTransition("prepared plan review requires the expected approved design")
        approval = self.workflow.current_approval(intent.project_id, ApprovalStage.DESIGN)
        design = self.artifacts.read(
            intent.project_id, ResearchArtifactType.DESIGN, approval.artifact_version
        )
        if (
            design is None
            or design.content_hash != approval.artifact_hash
            or design.content.get("execution_route") != "prepared_package"
        ):
            raise ValueError("prepared plan requires an approved prepared-package design")
        directory = self.layout.project_dir(intent.project_id)
        if isinstance(request, ModelingPlanReview):
            draft, models = modeling_plan_draft(directory, intent.project_id, request, design)
        else:
            draft, models = prepared_plan_draft(
                directory, intent.project_id, request, design.content_hash
            )
        artifact = self.artifacts.write_next(
            intent.project_id, ResearchArtifactType.PLAN, draft.model_dump(mode="json")
        )
        planned = PlannedArtifact(
            artifact=artifact, model_sources=(), evidence_refs=draft.evidence_refs
        )
        self._append_draft(planned, EventType.PLAN_DRAFTED, state=state)
        return {
            **self._planned_result(planned, WorkflowPhase.PLAN_REVIEW),
            "revision": state.revision + 1,
            "prepared_execution_package_hash": draft.prepared_execution_package_hash,
            "binding_revision": request.binding_revision,
            "bound_research_models": models,
        }

    def _append_draft(self, planned: PlannedArtifact, event_type: EventType, *, state=None) -> None:
        if state is None:
            state = self.workflow.status(planned.artifact.project_id)
        if (state.phase, event_type) not in TRANSITIONS:
            raise InvalidTransition(f"event {event_type.value} is invalid from phase {state.phase}")
        event = make_event(
            state.project_id,
            state.revision + 1,
            event_type,
            "model:planning",
            {
                "artifact_type": planned.artifact.artifact_type.value,
                "artifact_version": planned.artifact.version,
                "artifact_hash": planned.artifact.content_hash,
            },
            previous_hash=state.last_event_hash,
        )
        self.workflow.event_store.append(event, expected_revision=state.revision)

    @staticmethod
    def _planned_result(planned: PlannedArtifact, phase: WorkflowPhase) -> dict[str, object]:
        return {
            "phase": phase.value,
            "artifact_version": planned.artifact.version,
            "artifact_hash": planned.artifact.content_hash,
            "model_sources": [item.model_dump(mode="json") for item in planned.model_sources],
            "evidence_refs": list(planned.evidence_refs),
        }


def build_runtime(
    settings: RuntimeSettings,
    *,
    overrides: RuntimeOverrides | None = None,
    environ: Mapping[str, str] | None = None,
) -> WorkflowCodexBackend:
    loaded = _load_runtime_config(settings, environ)
    component_identity: dict[str, JsonValue] | None = None
    component_binding = None
    codex_policy: CodexModelPolicy | None = None
    if loaded is not None:
        try:
            binding = validate_llm_matgen_binding(
                loaded.config,
                project_root=settings.project_root,
            )
        except ComponentBindingError:
            raise
        component_identity = binding.public_identity().model_dump(mode="json")
        component_binding = binding
        if loaded.config.llm.mode is LlmMode.CODEX:
            codex_policy = CodexModelPolicy(loaded.config.llm.codex)
    layout = StorageLayout(settings.data_root)
    artifacts = ResearchArtifactStore(layout)
    research_contexts = ResearchContextService(layout, artifacts)
    workflow = WorkflowService(EventStore(layout), artifacts=artifacts)
    selected = overrides or RuntimeOverrides()
    sessions = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "sessions"
    co_host = CoResearchHostBridge(
        layout.root / "projects", identity_reader=CodexSessionIdentityReader(sessions)
    )
    scicrucible_binding = (
        resolve_scicrucible_binding(loaded.config.knowledge)
        if loaded is not None
        else SciCrucibleBinding(
            root=None, python=Path(sys.executable), source="unconfigured", status="unavailable"
        )
    )
    scicrucible_client = SciCrucibleClient(scicrucible_binding)
    design_service = DesignService(
        layout,
        artifacts,
        loaded.config.learning if loaded else None,
        program_root=settings.project_root,
    )

    def tool_context(project_id: str, *, evidence_only: bool = False) -> ToolDecisionContext:
        current = research_contexts.read(project_id)
        snapshot = (
            inspect_scicrucible(scicrucible_binding)
            if scicrucible_binding.root is not None
            else CapabilitySnapshot(status="unavailable")
        )
        return build_tool_context(
            project_id,
            capability_snapshot=snapshot,
            design_capabilities=(
                None
                if evidence_only
                else inspect_design_capabilities(loaded.config.learning if loaded else None)
            ),
            research_context=ResearchContext.model_validate(current.content) if current else None,
            evidence_only=evidence_only,
        )

    provider = tool_context
    codex_planning = CodexArtifactPlanningSteps(artifacts, co_host, tool_context_provider=provider)

    def call_scicrucible(intent: UserIntent) -> object:
        raw = dict(intent.payload)
        for name, value in (("project_id", intent.project_id), ("actor", intent.actor)):
            if name in raw and raw[name] != value:
                raise ValueError(f"SciCrucible {name} differs from calling intent")
            raw[name] = value
        if not isinstance(raw.get("payload", {}), dict):
            raise SciCrucibleParameterError("SciCrucible action payload must be an object")
        try:
            request = SciCrucibleRequest.model_validate(raw)
        except ValidationError as exc:
            locations = []
            for error in exc.errors(include_input=False, include_context=False):
                loc = error["loc"]
                # Inner payload validators report their field without
                # the envelope. Avoid printing invalid input or secrets.
                if not loc or loc[0] not in SciCrucibleRequest.model_fields:
                    loc = ("payload", *loc)
                path = "/".join(str(part).replace("~", "~0").replace("/", "~1") for part in loc)
                locations.append("/" + path)
            field_list = ", ".join(sorted(set(locations)))
            raise SciCrucibleParameterError(
                f"SciCrucible {raw.get('action', 'action')} request rejected at {field_list}. "
                "Use the contract for the selected action."
            ) from exc
        if request.action.endswith("_calculation") and intent.actor is None:
            raise ValueError("calculation action requires explicit actor")
        project_dir = layout.project_dir(intent.project_id)
        result = scicrucible_client.execute(request, workspace=project_dir)
        content = result.model_dump(mode="json")
        digest = canonical_sha256(content)
        directory = project_dir / "knowledge-results"
        if not directory.resolve().is_relative_to(project_dir.resolve()):
            raise ValueError("SciCrucible receipt directory escapes project")
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{digest}.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != content:
                raise ValueError("SciCrucible result receipt conflict")
        else:
            _atomic_json(path, content)
        response = {**content, "receipt_ref": f"scicrucible-result://{intent.project_id}/{digest}"}
        response["summary"] = normalize_result(response, request=request, workspace=project_dir)
        if request.action == "capabilities":
            response["request_contracts"] = public_request_contracts()
        return response

    def default_planning(store: ResearchArtifactStore) -> PlanningSteps:
        if loaded is not None and loaded.config.llm.mode is LlmMode.CODEX:
            return codex_planning
        model_settings = (
            _openai_settings(loaded)
            if loaded is not None
            else OpenAICompatibleSettings.from_env(environ)
        )
        router = build_model_router(model_settings, _JsonValidator())
        return RoutedPlanningSteps(router, store, tool_context_provider=provider)

    operations = _RuntimeOperations(
        workflow,
        artifacts,
        DiscussionStore(layout),
        WebEvidenceStore(layout),
        layout,
        selected.planning_factory or default_planning,
        selected.phase_operations,
        selected.research_execution_context,
        research_contexts,
        (
            loaded.config.research.collaboration_mode
            if loaded is not None
            else ResearchCollaborationMode.COLLABORATIVE
        ),
    )
    research_authorizations = ResearchAuthorizationService(
        workflow, selected.research_execution_context
    )
    design_service.execution_scopes = research_authorizations
    execution_runtime = ApprovedExecutionRuntime(workflow, research_authorizations)

    from llm_materials.workflow import additional_batches

    def revoke_batch(intent: UserIntent):
        return additional_batches.decide(
            workflow,
            intent.project_id,
            version=intent.payload.get("manifest_version"),
            digest=intent.payload.get("manifest_hash"),
            actor=intent.actor,
            revoke=True,
        )

    def batch_reviews(project_id, result):
        for row in result["batches"]:
            if "error" in row or row["approval_state"] != "approved":
                continue
            status = row.get("execution_status") or operations._execution_status(
                project_id, manifest_version=row["manifest_version"]
            )
            if status and status.get("submission_hash") == row["manifest_hash"]:
                row.update(operations._execution_status_payload(status))
        if result.get("phase") != WorkflowPhase.EXECUTION_COMPLETED:
            return result
        for row in result["batches"]:
            if "error" in row or row["approval_state"] != "approved":
                continue
            status = row.get("execution_status") or operations._execution_status(
                project_id, manifest_version=row["manifest_version"]
            )
            if status and status.get("submission_hash") in (None, row["manifest_hash"]):
                row.update(
                    operations._execution_review_payload(
                        project_id,
                        status,
                        submission_hash=row["manifest_hash"],
                        manifest_version=row["manifest_version"],
                    )
                )
        return result

    def collect_execution_outputs(intent: UserIntent) -> object:
        result = execution_runtime.run_cycle(intent.project_id, collect_outputs=True)
        if result is None:
            raise CapabilityUnavailable("no configured approved execution batch to collect")
        if "batches" in result:
            return batch_reviews(intent.project_id, result)
        status = result["execution_status"]
        return {
            **result,
            **operations._execution_status_payload(status),
            **operations._execution_review_payload(
                intent.project_id, status, submission_hash=result.get("submission_hash")
            ),
        }

    def prepare_research_authorization(intent: UserIntent) -> object:
        from llm_materials.design.authorization import parse_authorization

        scope = parse_authorization(intent.payload.get("scope"))
        if scope.project_id != intent.project_id:
            raise ValueError("research authorization project mismatch")
        return research_authorizations.prepare(scope)

    def decide_research_authorization(intent: UserIntent) -> object:
        version = intent.payload.get("artifact_version")
        digest = intent.payload.get("artifact_hash")
        if (
            not isinstance(version, int)
            or isinstance(version, bool)
            or not isinstance(digest, str)
            or intent.actor is None
        ):
            raise ValueError("research authorization requires version, hash and explicit actor")
        return research_authorizations.decide(
            intent.project_id,
            version,
            digest,
            intent.actor,
            revoke=intent.kind is IntentKind.REVOKE_RESEARCH_AUTHORIZATION,
            rolling_parent=intent.payload.get("rolling_parent"),
            hto_confirmation=intent.payload.get("hto_confirmation"),
        )

    def bind_submission_scope(intent: UserIntent) -> object:
        from llm_materials.design.authorization import DesignScopeEvidence

        model = (
            DesignScopeEvidence
            if intent.payload.get("schema_version") == "design-scope-evidence/1.0"
            else SubmissionScopeEvidence
        )
        return research_authorizations.bind_submission(
            intent.project_id, model.model_validate(intent.payload)
        )

    def record_stage_completion(intent: UserIntent) -> object:
        manifest_hash = intent.payload.get("manifest_hash")
        check_id = intent.payload.get("check_id")
        outputs = intent.payload.get("outputs")
        if (
            not isinstance(manifest_hash, str)
            or not isinstance(check_id, str)
            or not isinstance(outputs, dict)
            or any(not isinstance(value, str) for value in outputs.values())
        ):
            raise ValueError("completion requires manifest_hash, output hashes and check_id")
        return research_authorizations.record_completion(
            intent.project_id, manifest_hash, outputs, check_id
        )

    structure_service = (
        StructureOperationService(
            layout,
            workflow,
            artifacts,
            component_identity or {},
            external_binding=component_binding,
            mp_api_key=(
                loaded.config.external_services.materials_project.api_key.get_secret_value()
                if loaded is not None
                and loaded.config.external_services.materials_project.api_key is not None
                else None
            ),
        )
        if component_binding is not None
        else None
    )

    def structure_capabilities(intent: UserIntent) -> object:
        if component_binding is None:
            raise CapabilityUnavailable("LLM-MatGen component is not configured")
        generator = intent.payload.get("generator")
        if generator is not None and not isinstance(generator, str):
            raise ValueError("generator must be a string")
        return describe_capabilities(component_binding, generator=generator)

    def discover_tools(intent: UserIntent) -> object:
        topic = intent.payload.get("topic")
        if set(intent.payload) != {"topic"} or topic not in ("evidence", "structure"):
            raise ValueError("discover_tools requires topic=evidence or topic=structure")
        if topic == "evidence":
            return tool_context(intent.project_id, evidence_only=True).model_dump(mode="json")

        layout.project_dir(intent.project_id)
        capabilities = None
        reason = "LLM-MatGen 未配置"
        if component_binding is not None:
            try:
                capabilities = describe_capabilities(component_binding, generator=None)
            except ImportError:
                reason = "LLM-MatGen 能力目录无法导入；检查所用 Python 环境"
            except RuntimeError as exc:
                if str(exc) != "LLM_MATGEN_SOURCE_MISMATCH":
                    raise
                reason = "载入的 LLM-MatGen 与配置绑定的组件来源不一致"
        card = ToolCard(
            tool_id="matgen.capabilities",
            purpose="发现当前绑定的结构工具与生成器",
            use_when="导入、生成或装饰结构，例如构造替位、空位、固溶体或表面",
            required_inputs=("generator 可选；选定生成器后填写目录中的名称",),
            returns="生成器与支持状态；指定 generator 时返回输入和参数 Schema",
            availability="available" if capabilities is not None else "unavailable",
            side_effect="只读",
            authorization="能力发现为只读；结构生成沿用现有操作授权",
            invocation={
                "kind": "matgen_capabilities",
                "project_id": intent.project_id,
                "payload": {},
            },
            skill_ref=".agents/skills/llm-materials-research/references/structure-generation.md",
        )
        return {
            "tools": [card.model_dump(mode="json")],
            "capabilities": capabilities,
            "evidence_gaps": [reason] if capabilities is None else [],
        }

    def prepare_structures(intent: UserIntent) -> object:
        if structure_service is None:
            raise CapabilityUnavailable("LLM-MatGen component is not configured")
        raw = intent.payload.get("structure_operation")
        if not isinstance(raw, dict):
            raise ValueError("prepare_structures requires structure_operation object")
        from llm_materials.workflow.prepared_package import check_model_sources, local_modeling_plan

        model_plan = local_modeling_plan(workflow, intent.project_id)
        if model_plan:
            check_model_sources(layout.project_dir(intent.project_id), model_plan)
        if "modeling_correction" in intent.payload:
            return structure_service.prepare(intent.project_id, raw, correction=intent.payload["modeling_correction"])
        return structure_service.prepare(intent.project_id, raw)

    def execute_structures(intent: UserIntent) -> object:
        if structure_service is None:
            raise CapabilityUnavailable("LLM-MatGen component is not configured")
        version = intent.payload.get("manifest_version")
        digest = intent.payload.get("manifest_hash")
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise ValueError("manifest_version must be a positive integer")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError("manifest_hash must be a SHA-256 digest")
        return structure_service.execute(intent.project_id, version, digest)

    def approve_with_structures(intent: UserIntent) -> object:
        approval = intent.approval
        assert approval is not None
        if approval.stage is ApprovalStage.SUBMISSION:
            candidate = artifacts.read(
                intent.project_id, ResearchArtifactType.SUBMISSION, approval.artifact_version
            )
            if candidate and "additional_batch" in candidate.content:
                return additional_batches.decide(
                    workflow,
                    intent.project_id,
                    version=approval.artifact_version,
                    digest=approval.artifact_hash,
                    actor=approval.actor,
                    revoke=False,
                )
        if approval.stage is ApprovalStage.ACTION:
            if structure_service is None:
                raise CapabilityUnavailable("LLM-MatGen component is not configured")
            return structure_service.approve_action(
                intent.project_id,
                approval.artifact_version,
                approval.artifact_hash,
                approval.actor,
            )
        return WorkflowCodexBackend(workflow).execute(intent)

    from .workflow.research_updates import handle as autonomy_handle, inbox as research_inbox

    def status_with_structures(intent: UserIntent) -> object:
        base = WorkflowCodexBackend(
            workflow,
            capability_assessor=(
                None
                if component_binding is None
                else lambda required: assess_llm_matgen_lammps_export(
                    component_binding, required_features=required
                )
            ),
        ).execute(intent)
        decision = additional_batches.slot_limit_decision(workflow, intent.project_id)
        observation = {}
        state = base.get("project") if isinstance(base, dict) else base
        if getattr(state, "phase", None) in (WorkflowPhase.READY_TO_SUBMIT, WorkflowPhase.EXECUTING):
            parent = workflow.current_approval(intent.project_id, ApprovalStage.SUBMISSION)
            if parent:
                children = additional_batches.members(workflow, intent.project_id, parent)
                if children:
                    rows = additional_batches.recovery_rows(workflow, intent.project_id, parent, children)
                    observation = batch_reviews(intent.project_id, {"batches": rows})
                else:
                    snapshot = operations._execution_status(intent.project_id)
                    if snapshot and snapshot.get("submission_hash") == parent.artifact_hash:
                        observation = operations._execution_status_payload(snapshot)
        try:
            notices = research_inbox(research_authorizations, intent.project_id)
            if notices:
                observation["research_updates"] = notices
        except (RuntimeError, ValueError, OSError, KeyError):
            observation["research_updates"] = {"error":"RESEARCH_UPDATES_UNAVAILABLE"}
        if structure_service is None:
            if decision is None and not observation:
                return base
            project_payload = base if isinstance(base, dict) else base.model_dump(mode="json")
        else:
            project_payload = base if isinstance(base, dict) else {"project": base}
            project_payload = {**project_payload, **structure_service.status(intent.project_id)}
        if decision is not None:
            project_payload = {**project_payload, "project_slot_limit": {
                "version": decision.version, **decision.content,
            }}
        return {**project_payload, **observation}

    def resume_with_structures(intent: UserIntent) -> object:
        base = operations.resume(intent)
        base = {**base, "tool_context": tool_context(intent.project_id).model_dump(mode="json")}
        recovery: dict[str, Any] = {}
        parent = workflow.current_approval(intent.project_id, ApprovalStage.SUBMISSION)
        appended = additional_batches.members(workflow, intent.project_id, parent) if parent else []
        if not appended and parent and base["phase"] in (WorkflowPhase.READY_TO_SUBMIT, WorkflowPhase.EXECUTING):
            snapshot = operations._execution_status(intent.project_id)
            if snapshot and snapshot.get("submission_hash") == parent.artifact_hash:
                base.update(operations._execution_status_payload(snapshot))
        if appended:
            recovery = batch_reviews(
                intent.project_id,
                {
                    "phase": base["phase"],
                    "batches": additional_batches.recovery_rows(
                        workflow, intent.project_id, parent, appended
                    ),
                },
            )
        elif base["phase"] == WorkflowPhase.EXECUTION_COMPLETED:
            status = operations._execution_status(intent.project_id)
            if status is not None:
                recovery = operations._execution_review_payload(intent.project_id, status)
        research = co_host.summaries(intent.project_id)
        if structure_service is None:
            return (
                {"workflow": base, "co_research": research, **recovery}
                if research
                else {**base, **recovery}
            )
        return {
            "workflow": base,
            "co_research": research,
            **structure_service.status(intent.project_id),
            **recovery,
        }

    def advance_with_structures(intent: UserIntent) -> object:
        result = advance_step(intent)
        if isinstance(result,dict):
            try:
                notices=research_inbox(research_authorizations,intent.project_id)
                if notices:
                    return {**result,"research_updates":notices}
            except (ValueError, RuntimeError, OSError, KeyError):
                return {**result,"research_updates":{"error":"RESEARCH_UPDATES_UNAVAILABLE"}}
        return result

    def advance_step(intent: UserIntent) -> object:
        from llm_materials.workflow.prepared_package import (
            PreparedPlanReview,
            local_modeling_plan,
            require_modeling_results,
        )

        if "modeling_plan" in intent.payload or "prepared_plan" in intent.payload:
            if workflow.status(intent.project_id).phase is WorkflowPhase.READY:
                if "prepared_plan" not in intent.payload:
                    raise InvalidTransition("modeling plan requires design approval")
                require_modeling_results(
                    structure_service, intent.project_id,
                    PreparedPlanReview.model_validate(intent.payload["prepared_plan"]),
                )
            return operations.advance(intent)
        if workflow.status(intent.project_id).phase is WorkflowPhase.SUBMISSION_REVIEW:
            try:
                derived = research_authorizations.authorize_pending(intent.project_id)
            except (RuntimeError, ValueError) as exc:
                return {
                    "phase": WorkflowPhase.SUBMISSION_REVIEW.value,
                    "paused": True,
                    "pause_code": "RESEARCH_AUTHORIZATION_BLOCKED",
                    "reason": str(exc),
                    "next_safe_actions": ["resolve the reported scope or evidence mismatch"],
                }
            if derived is not None:
                return {
                    "phase": WorkflowPhase.READY_TO_SUBMIT.value,
                    "paused": False,
                    "submission_approval": derived,
                    "next_safe_actions": ["execute the exact approved manifest"],
                }
        if workflow.status(intent.project_id).phase not in (selected.phase_operations or {}):
            execution_result = execution_runtime.run_cycle(intent.project_id)
            if execution_result is not None:
                if "batches" in execution_result:
                    return batch_reviews(intent.project_id, execution_result)
                return {
                    **execution_result,
                    **operations._execution_status_payload(execution_result["execution_status"]),
                }
        if (
            structure_service is not None
            and workflow.status(intent.project_id).phase is WorkflowPhase.READY
        ):
            pending = structure_service.next_approved_operation(intent.project_id)
            if pending is not None:
                result = structure_service.execute(
                    intent.project_id, pending.version, pending.content_hash
                )
                return {"phase": "ready", "structure_operation": result}
        if workflow.status(intent.project_id).phase is WorkflowPhase.READY and local_modeling_plan(
            workflow, intent.project_id
        ):
            return {"phase": "ready", "paused": True, "pause_code": "LOCAL_MODELING_ONLY"}
        return operations.advance(intent)

    return WorkflowCodexBackend(
        workflow,
        operations={
            **_co_research_operations(co_host, codex_planning, workflow, research_contexts),
            IntentKind.DISCUSS: operations.discuss,
            IntentKind.SUBMIT_DESIGN_FOR_REVIEW: operations.submit_design_for_review,
            IntentKind.RUN_UNTIL_PAUSE: advance_with_structures,
            IntentKind.RESUME: resume_with_structures,
            IntentKind.UPDATE_RESEARCH_CONTEXT: operations.update_research_context,
            IntentKind.SCICRUCIBLE: call_scicrucible,
            IntentKind.MATERIAL_DESIGN: lambda intent: design_service.dispatch(
                intent.project_id, DesignRequest.model_validate(intent.payload), intent.actor
            ).model_dump(mode="json"),
            IntentKind.ADD_WEB_EVIDENCE: operations.add_web_evidence,
            IntentKind.DISCOVER_TOOLS: discover_tools,
            IntentKind.MATGEN_CAPABILITIES: structure_capabilities,
            IntentKind.PREPARE_STRUCTURES: prepare_structures,
            IntentKind.EXECUTE_STRUCTURES: execute_structures,
            IntentKind.STATUS: status_with_structures,
            IntentKind.APPROVE: approve_with_structures,
            IntentKind.PREPARE_RESEARCH_AUTHORIZATION: prepare_research_authorization,
            IntentKind.APPROVE_RESEARCH_AUTHORIZATION: decide_research_authorization,
            IntentKind.REVOKE_RESEARCH_AUTHORIZATION: decide_research_authorization,
            IntentKind.BIND_SUBMISSION_SCOPE: bind_submission_scope,
            IntentKind.RECORD_STAGE_COMPLETION: record_stage_completion,
            IntentKind.RESEARCH_AUTONOMY: lambda intent: autonomy_handle(research_authorizations,intent),
            IntentKind.PREPARE_ADDITIONAL_BATCH: lambda intent: additional_batches.prepare(
                workflow, research_authorizations, intent.project_id, intent.payload
            ),
            IntentKind.REVOKE_ADDITIONAL_BATCH: revoke_batch,
            IntentKind.UPDATE_PROJECT_SLOT_LIMIT: lambda intent: additional_batches.update_project_slot_limit(
                workflow, research_authorizations, intent.project_id, intent.payload, intent.actor
            ),
            IntentKind.COLLECT_EXECUTION_OUTPUTS: collect_execution_outputs,
        },
        runtime_context={
            "config_hash": loaded.canonical_hash if loaded is not None else "legacy-env",
            "llm_mode": (
                loaded.config.llm.mode.value if loaded is not None else "openai_compatible"
            ),
            "knowledge_roots_configured": (len(settings.knowledge_roots) if loaded is None else 3),
            "llm_matgen": component_identity,
        },
        routing_policy=codex_policy,
        capability_assessor=(
            None
            if component_binding is None
            else lambda required: assess_llm_matgen_lammps_export(
                component_binding, required_features=required
            )
        ),
    )


def _co_research_operations(
    host: CoResearchHostBridge,
    planning: CodexArtifactPlanningSteps,
    workflow: WorkflowService,
    contexts: ResearchContextService,
) -> dict[IntentKind, Callable[[UserIntent], object]]:
    """Thin intent adapters; host actions themselves are performed by Codex, not Python."""

    def dispatch_intent(intent: UserIntent) -> object:
        workflow.status(
            intent.project_id
        )  # Existing project required; no implicit research creation.
        p, project = cast(dict[str, Any], dict(intent.payload)), intent.project_id
        kind = intent.kind
        if kind is IntentKind.BIND_CO_RESEARCH_POLICY:
            return host.bind_policy(
                project,
                CoResearchPolicy.model_validate(p["policy"]),
                actor=intent.actor or "",
                approved_hash=p["approved_hash"],
            )
        if kind is IntentKind.PREPARE_CO_RESEARCH:
            return host.prepare(project, **p)
        if kind is IntentKind.CLAIM_CO_RESEARCH_DISPATCH:
            return host.claim(project, **p)
        if kind is IntentKind.RECORD_HOST_DISPATCH:
            host.attach(project, **p)
            return {"attached": True}
        if kind is IntentKind.RECORD_HOST_RESULT:
            return host.complete(project, **p)
        if kind is IntentKind.RESUME_CO_RESEARCH:
            return host.resume(project, **p)
        if kind is IntentKind.FOLLOWUP_CO_RESEARCH:
            return host.followup(project, **p)
        if kind is IntentKind.REPLACE_CO_RESEARCH:
            return host.replace(project, **p)
        if kind is IntentKind.EXTEND_CO_RESEARCH_BUDGET:
            return host.extend_budget(project, actor=intent.actor or "", **p)
        if kind is IntentKind.SUBMIT_CODEX_PLANNING:
            return planning.publish(project, **p)
        result = host.synthesize(project, **p)
        previous = contexts.read(project)
        if previous is not None:
            context = ResearchContext.model_validate(previous.content)
            marker = f"routing/discussions/{p['discussion']}.json"
            if marker not in context.progress_markdown:
                context = context.model_copy(
                    update={
                        "progress_markdown": context.progress_markdown
                        + f"\n\n共研结论：{result['decision']}。依据：{result['rationale']}。"
                        + f"记录：{marker}"
                    }
                )
                contexts.update(project, context, expected_version=previous.version)
        return {
            **result,
            "main_report_action": "integrate scientific findings into existing main report",
        }

    def execute(intent: UserIntent) -> object:
        try:
            return dispatch_intent(intent)
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "invalid co-research request fields or missing referenced record"
            ) from exc

    return {
        kind: execute
        for kind in (
            IntentKind.BIND_CO_RESEARCH_POLICY,
            IntentKind.PREPARE_CO_RESEARCH,
            IntentKind.CLAIM_CO_RESEARCH_DISPATCH,
            IntentKind.RECORD_HOST_DISPATCH,
            IntentKind.RECORD_HOST_RESULT,
            IntentKind.FOLLOWUP_CO_RESEARCH,
            IntentKind.REPLACE_CO_RESEARCH,
            IntentKind.EXTEND_CO_RESEARCH_BUDGET,
            IntentKind.RESUME_CO_RESEARCH,
            IntentKind.RECORD_CO_RESEARCH_SYNTHESIS,
            IntentKind.SUBMIT_CODEX_PLANNING,
        )
    }


def _load_runtime_config(
    settings: RuntimeSettings,
    environ: Mapping[str, str] | None,
) -> LoadedLocalConfig | None:
    if settings.config_path is None and settings.project_root is None:
        return None
    project_root = settings.project_root or Path.cwd()
    try:
        return load_local_config(
            settings.config_path,
            project_root=project_root,
            environ=environ,
        )
    except ConfigLoadError as exc:
        raise ConfigurationRequired(
            "CONFIGURATION_REQUIRED: initialize the private local configuration"
        ) from exc


def _openai_settings(loaded: LoadedLocalConfig) -> OpenAICompatibleSettings:
    service = loaded.config.llm.openai_compatible
    assert service.base_url is not None
    assert service.api_key is not None
    assert service.low_cost_model is not None
    assert service.strong_model is not None
    assert service.reviewer_model is not None
    return OpenAICompatibleSettings(
        base_url=service.base_url.rstrip("/"),
        api_key=service.api_key,
        low_cost_model=service.low_cost_model,
        strong_model=service.strong_model,
        reviewer_model=service.reviewer_model,
        timeout_seconds=120,
        max_retries=2,
        capabilities=ProviderCapabilities(),
    )


def _strings(
    value: object,
    previous: DiscussionState | None,
    field: str,
) -> tuple[str, ...]:
    if value is None:
        return tuple(getattr(previous, field)) if previous is not None else ()
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ValueError(f"{field} must be a list of non-empty strings")
    return tuple(item.strip() for item in value)
