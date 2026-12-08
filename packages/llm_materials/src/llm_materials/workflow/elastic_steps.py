"""Composition layer for existing elastic preparation components."""

from __future__ import annotations

from collections.abc import Callable

from pydantic import JsonValue, model_validator
from scientific_reasoning.models import PermissionLevel

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.execution.models import NormalizedExecutionState
from llm_materials.validation.static import StaticValidationReport

from .approval import ApprovalService, content_hash
from .orchestration import CapabilityUnavailable, StepValidationError
from .states import WorkflowPhase
from .views import PauseCode


class ElasticPreparationRequest(StrictContract):
    project_id: NonEmptyStr
    property_kind: NonEmptyStr
    structure_request: dict[str, JsonValue]
    builder_inputs: dict[str, JsonValue]
    task_inputs: dict[str, JsonValue]
    resource_inputs: dict[str, JsonValue]
    potential_hash: Sha256Hex
    structure_hash: Sha256Hex
    recipe_hash: Sha256Hex
    profile_hash: Sha256Hex
    model_contract_hash: Sha256Hex


class SubmissionManifest(StrictContract):
    version: int
    potential_hash: Sha256Hex
    structure_hash: Sha256Hex
    recipe_hash: Sha256Hex
    profile_hash: Sha256Hex
    model_contract_hash: Sha256Hex
    preflight_hash: Sha256Hex
    input_hashes: tuple[Sha256Hex, ...]
    content_hash: Sha256Hex

    @model_validator(mode="after")
    def verify_content_hash(self) -> SubmissionManifest:
        expected = content_hash(self.model_dump(mode="json", exclude={"content_hash"}))
        if self.content_hash != expected:
            raise ValueError("submission manifest content hash mismatch")
        return self

    @classmethod
    def create(
        cls,
        *,
        potential_hash: str,
        structure_hash: str,
        recipe_hash: str,
        profile_hash: str,
        model_contract_hash: str,
        preflight_hash: str,
        input_hashes: tuple[str, ...],
    ) -> SubmissionManifest:
        payload: dict[str, object] = {
            "version": 1,
            "potential_hash": potential_hash,
            "structure_hash": structure_hash,
            "recipe_hash": recipe_hash,
            "profile_hash": profile_hash,
            "model_contract_hash": model_contract_hash,
            "preflight_hash": preflight_hash,
            "input_hashes": input_hashes,
        }
        return cls(
            version=1,
            potential_hash=potential_hash,
            structure_hash=structure_hash,
            recipe_hash=recipe_hash,
            profile_hash=profile_hash,
            model_contract_hash=model_contract_hash,
            preflight_hash=preflight_hash,
            input_hashes=input_hashes,
            content_hash=content_hash(payload),
        )


class ElasticPreparationResult(StrictContract):
    phase: WorkflowPhase
    manifest: SubmissionManifest
    attempt_id: NonEmptyStr


class ElasticPreparationSteps:
    """Call existing components in order; never submit a prepared attempt."""

    def __init__(
        self,
        *,
        matgen: Callable[[object], object],
        input_builder: Callable[[object], object],
        static_validator: Callable[[object], object],
        preflight_builder: Callable[[object], object],
        dispatcher_prepare: Callable[[object, object], object],
        submitter: Callable[[object], object] | None = None,
    ) -> None:
        self._matgen = matgen
        self._input_builder = input_builder
        self._static_validator = static_validator
        self._preflight_builder = preflight_builder
        self._dispatcher_prepare = dispatcher_prepare
        self._submitter = submitter

    def prepare(self, request: ElasticPreparationRequest) -> ElasticPreparationResult:
        if request.property_kind != "elastic_constants":
            raise CapabilityUnavailable(
                "this preparation entrypoint supports elastic constants only; "
                "diffusion has staged recipes but is not wired into this entrypoint"
            )
        structure = self._matgen(request.structure_request)
        bundle = self._input_builder(
            {**request.builder_inputs, "structure": structure}
        )
        static_report = self._static_validator(bundle)
        if not isinstance(static_report, StaticValidationReport):
            raise StepValidationError("static validation returned an invalid report")
        if not static_report.can_generate_preflight:
            raise StepValidationError("static validation did not authorize preflight")
        preflight = self._preflight_builder(
            {"bundle": bundle, "static_report": static_report}
        )
        if not isinstance(preflight, dict):
            raise StepValidationError("preflight builder returned an invalid package")
        preflight_hash = preflight.get("preflight_hash")
        if not isinstance(preflight_hash, str):
            raise StepValidationError("preflight package has no binding hash")
        attempt = self._dispatcher_prepare(
            preflight.get("task", request.task_inputs),
            preflight.get("resources", request.resource_inputs),
        )
        attempt_id = (
            attempt.get("attempt_id")
            if isinstance(attempt, dict)
            else getattr(attempt, "attempt_id", None)
        )
        if not isinstance(attempt_id, str) or not attempt_id:
            raise StepValidationError("dispatcher prepare returned no attempt ID")

        manifest = SubmissionManifest.create(
            potential_hash=request.potential_hash,
            structure_hash=request.structure_hash,
            recipe_hash=request.recipe_hash,
            profile_hash=request.profile_hash,
            model_contract_hash=request.model_contract_hash,
            preflight_hash=preflight_hash,
            input_hashes=(
                content_hash(structure),
                content_hash(bundle),
                content_hash(static_report),
                content_hash(preflight),
            ),
        )
        return ElasticPreparationResult(
            phase=WorkflowPhase.SUBMISSION_REVIEW,
            manifest=manifest,
            attempt_id=attempt_id,
        )


class ElasticPostSubmissionRequest(StrictContract):
    """Immutable bindings required to enter the submitted-work loop."""

    project_id: NonEmptyStr
    attempt_id: NonEmptyStr
    manifest_version: int
    manifest_hash: Sha256Hex
    next_action_level: PermissionLevel
    analysis_refs: tuple[NonEmptyStr, ...]
    web_evidence_refs: tuple[NonEmptyStr, ...] = ()


class ResearchResultLayers(StrictContract):
    """Keep computed facts separate from each class of supporting evidence."""

    simulation_facts: tuple[NonEmptyStr, ...] = ()
    knowledge_evidence: tuple[NonEmptyStr, ...] = ()
    web_evidence: tuple[NonEmptyStr, ...] = ()
    model_priors: tuple[NonEmptyStr, ...] = ()


class ElasticPostSubmissionResult(StrictContract):
    state: NormalizedExecutionState | None
    pause_code: PauseCode | None
    requires_user_action: bool
    layers: ResearchResultLayers = ResearchResultLayers()
    report_ref: NonEmptyStr | None = None


class ElasticPostSubmissionSteps:
    """Close one elastic run after an exact submission approval.

    Concrete DPDispatcher, collector, analysis and reasoning implementations are
    injected so this policy layer stays scheduler- and model-neutral.
    """

    def __init__(
        self,
        *,
        approvals: ApprovalService,
        submit: Callable[[object], object],
        monitor: Callable[[object], NormalizedExecutionState],
        collect: Callable[[object], object],
        analyze: Callable[[object], object],
        knowledge_reason: Callable[[object], object],
        propose_next: Callable[[object], object],
        report: Callable[[object], str],
    ) -> None:
        self._approvals = approvals
        self._submit = submit
        self._monitor = monitor
        self._collect = collect
        self._analyze = analyze
        self._knowledge_reason = knowledge_reason
        self._propose_next = propose_next
        self._report = report

    def run(self, request: ElasticPostSubmissionRequest) -> ElasticPostSubmissionResult:
        if not self._approvals.is_submission_approved(
            request.project_id,
            request.manifest_version,
            request.manifest_hash,
        ):
            return ElasticPostSubmissionResult(
                state=None,
                pause_code=PauseCode.APPROVAL_REQUIRED,
                requires_user_action=True,
            )

        attempt = self._submit(request.attempt_id)
        state = self._monitor(attempt)
        if state in {
            NormalizedExecutionState.UNSUBMITTED,
            NormalizedExecutionState.WAITING,
            NormalizedExecutionState.RUNNING,
            NormalizedExecutionState.COMPLETING,
        }:
            return ElasticPostSubmissionResult(
                state=state,
                pause_code=PauseCode.EXTERNAL_STATE_UNCERTAIN,
                requires_user_action=False,
            )
        if state in {
            NormalizedExecutionState.SUBMISSION_UNCERTAIN,
            NormalizedExecutionState.NEEDS_ATTENTION,
        }:
            return ElasticPostSubmissionResult(
                state=state,
                pause_code=PauseCode.EXTERNAL_STATE_UNCERTAIN,
                requires_user_action=True,
            )
        if state in {
            NormalizedExecutionState.FAILED,
            NormalizedExecutionState.TERMINATED,
        }:
            return ElasticPostSubmissionResult(
                state=state,
                pause_code=PauseCode.VALIDATION_FAILED,
                requires_user_action=True,
            )

        collected = self._collect(attempt)
        analysis = self._analyze(collected)
        reasoning = self._knowledge_reason(
            {"analysis": analysis, "analysis_refs": request.analysis_refs}
        )
        proposal = self._propose_next(
            {"analysis": analysis, "reasoning": reasoning}
        )
        report_ref = self._report(
            {"analysis": analysis, "reasoning": reasoning, "proposal": proposal}
        )
        layers = ResearchResultLayers(
            simulation_facts=_string_tuple(analysis, "facts"),
            knowledge_evidence=_string_tuple(reasoning, "evidence"),
            web_evidence=request.web_evidence_refs,
            model_priors=_string_tuple(reasoning, "model_priors"),
        )
        if request.next_action_level is PermissionLevel.L3:
            return ElasticPostSubmissionResult(
                state=state,
                pause_code=PauseCode.APPROVAL_REQUIRED,
                requires_user_action=True,
                layers=layers,
                report_ref=report_ref,
            )
        return ElasticPostSubmissionResult(
            state=state,
            pause_code=None,
            requires_user_action=False,
            layers=layers,
            report_ref=report_ref,
        )


def _string_tuple(value: object, key: str) -> tuple[str, ...]:
    if not isinstance(value, dict):
        return ()
    items = value.get(key, ())
    if not isinstance(items, (list, tuple)):
        return ()
    return tuple(item for item in items if isinstance(item, str) and item.strip())
