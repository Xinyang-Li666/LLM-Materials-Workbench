"""Structured and sanitized bridge between Codex intents and workflow services."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from pydantic import (
    BaseModel,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationInfo,
    field_validator,
    model_validator,
)

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.contracts.execution import ApprovalStage
from llm_materials.workflow.approval_bundle import ApprovalBundleItem
from llm_materials.workflow.events import EventType
from llm_materials.workflow.service import WorkflowService
from llm_materials.workflow.states import InvalidTransition

if TYPE_CHECKING:
    from llm_materials.routing.codex_policy import CodexModelPolicy


class IntentKind(StrEnum):
    BIND_CO_RESEARCH_POLICY = "bind_co_research_policy"
    PREPARE_CO_RESEARCH = "prepare_co_research"
    CLAIM_CO_RESEARCH_DISPATCH = "claim_co_research_dispatch"
    RECORD_HOST_DISPATCH = "record_host_dispatch"
    RECORD_HOST_RESULT = "record_host_result"
    FOLLOWUP_CO_RESEARCH = "followup_co_research"
    REPLACE_CO_RESEARCH = "replace_co_research"
    EXTEND_CO_RESEARCH_BUDGET = "extend_co_research_budget"
    RESUME_CO_RESEARCH = "resume_co_research"
    RECORD_CO_RESEARCH_SYNTHESIS = "record_co_research_synthesis"
    SUBMIT_CODEX_PLANNING = "submit_codex_planning"
    CREATE = "create"
    ARCHIVE = "archive"
    DISCUSS = "discuss"
    SUBMIT_DESIGN_FOR_REVIEW = "submit_design_for_review"
    STATUS = "status"
    APPROVE = "approve"
    APPROVE_BUNDLE = "approve_bundle"
    PREPARE_RESEARCH_AUTHORIZATION = "prepare_research_authorization"
    APPROVE_RESEARCH_AUTHORIZATION = "approve_research_authorization"
    REVOKE_RESEARCH_AUTHORIZATION = "revoke_research_authorization"
    BIND_SUBMISSION_SCOPE = "bind_submission_scope"
    RESEARCH_AUTONOMY = "research_autonomy"
    RECORD_STAGE_COMPLETION = "record_stage_completion"
    PREPARE_ADDITIONAL_BATCH = "prepare_additional_batch"
    UPDATE_PROJECT_SLOT_LIMIT = "update_project_slot_limit"
    REVOKE_ADDITIONAL_BATCH = "revoke_additional_batch"
    COLLECT_EXECUTION_OUTPUTS = "collect_execution_outputs"
    ADD_WEB_EVIDENCE = "add_web_evidence"
    RESUME = "resume"
    RUN_UNTIL_PAUSE = "run_until_pause"
    DISCOVER_TOOLS = "discover_tools"
    MATGEN_CAPABILITIES = "matgen_capabilities"
    PREPARE_STRUCTURES = "prepare_structures"
    EXECUTE_STRUCTURES = "execute_structures"
    UPDATE_RESEARCH_CONTEXT = "update_research_context"
    SCICRUCIBLE = "scicrucible"
    MATERIAL_DESIGN = "material_design"


class ApprovalIntent(StrictContract):
    stage: ApprovalStage
    artifact_version: int = Field(ge=1)
    artifact_hash: Sha256Hex
    actor: NonEmptyStr


_EXACT_JSON_OBJECT = TypeAdapter(dict[str, JsonValue])


class UserIntent(StrictContract):
    kind: IntentKind
    project_id: NonEmptyStr
    actor: NonEmptyStr | None = None
    message: NonEmptyStr | None = None
    approval: ApprovalIntent | None = None
    payload: dict[str, JsonValue] = {}

    @field_validator("payload", mode="wrap")
    @classmethod
    def preserve_frozen_package(cls, value, handler, info: ValidationInfo):
        # The package digest covers literal script text, including trailing newlines.
        if info.data.get("kind") in (IntentKind.PREPARE_ADDITIONAL_BATCH, IntentKind.RESEARCH_AUTONOMY):
            return _EXACT_JSON_OBJECT.validate_python(value)
        return handler(value)

    @model_validator(mode="after")
    def enforce_explicit_approval(self) -> UserIntent:
        if self.kind is IntentKind.APPROVE and self.approval is None:
            raise ValueError("approve intent requires an explicit approval object")
        if self.kind is not IntentKind.APPROVE and self.approval is not None:
            raise ValueError("approval data is forbidden for non-approve intents")
        if self.kind in (IntentKind.CREATE, IntentKind.ARCHIVE, IntentKind.SUBMIT_DESIGN_FOR_REVIEW) and self.actor is None:
            raise ValueError(f"{self.kind.value} intent requires actor")
        if self.kind is IntentKind.UPDATE_RESEARCH_CONTEXT and self.actor is None:
            raise ValueError("update_research_context intent requires actor")
        return self


class CodexRequest(StrictContract):
    request_id: NonEmptyStr
    intent: UserIntent


class CodexError(StrictContract):
    code: NonEmptyStr
    message: NonEmptyStr
    next_actions: tuple[NonEmptyStr, ...]


class CodexResponse(StrictContract):
    request_id: NonEmptyStr
    ok: bool
    result: dict[str, JsonValue] | None = None
    error: CodexError | None = None

    @model_validator(mode="after")
    def require_one_outcome(self) -> CodexResponse:
        if self.ok == (self.error is not None):
            raise ValueError("successful responses have results; failures have errors")
        return self


class CodexBackend(Protocol):
    def execute(self, intent: UserIntent) -> object: ...


class CodexBridge:
    def __init__(self, backend: CodexBackend) -> None:
        self._backend = backend

    def handle(self, request: CodexRequest) -> CodexResponse:
        try:
            result = _sanitize(self._backend.execute(request.intent))
            if not isinstance(result, dict):
                result = {"value": result}
            return CodexResponse(
                request_id=request.request_id,
                ok=True,
                result=result,
            )
        except (RuntimeError, ValueError) as exc:
            from .routing.planning_artifact import HostPlanningRequired

            if isinstance(exc, HostPlanningRequired):
                return CodexResponse(
                    request_id=request.request_id,
                    ok=True,
                    result={"host_handoff": _sanitize(exc.handoff)},
                )
            message = _sanitize_string(str(exc)) or "backend rejected the request"
            raw_code = getattr(exc, "code", "BACKEND_ERROR")
            code = raw_code if isinstance(raw_code, str) and raw_code else "BACKEND_ERROR"
            return CodexResponse(
                request_id=request.request_id,
                ok=False,
                error=CodexError(
                    code=code,
                    message=message,
                    next_actions=("Inspect project status and correct the structured request.",),
                ),
            )


AgentOperation = Callable[[UserIntent], object]


_ARCHIVED_PROJECT_INTENTS = frozenset({
    IntentKind.CREATE,  # Idempotent lookup for an existing project.
    IntentKind.ARCHIVE,
    IntentKind.STATUS,
    IntentKind.RESUME,
    IntentKind.DISCOVER_TOOLS,
    IntentKind.MATGEN_CAPABILITIES,
})


class WorkflowCodexBackend:
    """Core persistent operations plus injectable advanced orchestration actions."""

    def __init__(
        self,
        workflow: WorkflowService,
        *,
        operations: Mapping[IntentKind, AgentOperation] | None = None,
        runtime_context: Mapping[str, JsonValue] | None = None,
        routing_policy: CodexModelPolicy | None = None,
        capability_assessor: Callable[[tuple[str, ...]], object] | None = None,
    ) -> None:
        self._workflow = workflow
        self._operations = dict(operations or {})
        self._runtime_context = dict(runtime_context or {})
        self._routing_policy = routing_policy
        self._capability_assessor = capability_assessor

    @property
    def workflow(self) -> WorkflowService:
        return self._workflow

    @property
    def runtime_context(self) -> dict[str, JsonValue]:
        return dict(self._runtime_context)

    @property
    def routing_policy(self) -> CodexModelPolicy | None:
        return self._routing_policy

    def execute(self, intent: UserIntent) -> object:
        if intent.kind not in _ARCHIVED_PROJECT_INTENTS:
            events = self._workflow.event_store.read(intent.project_id)
            if events and events[-1].event_type is EventType.PROJECT_ARCHIVED:
                raise InvalidTransition("archived project cannot accept writes")
        operation = self._operations.get(intent.kind)
        if operation is not None:
            return operation(intent)
        if intent.kind is IntentKind.CREATE:
            assert intent.actor is not None
            return self._workflow.create_project(intent.project_id, intent.actor)
        if intent.kind is IntentKind.ARCHIVE:
            assert intent.actor is not None
            return self._workflow.archive_project(intent.project_id, intent.actor)
        if intent.kind is IntentKind.STATUS:
            status = self._workflow.status(intent.project_id)
            requested = intent.payload.get("required_capabilities")
            if requested is None:
                return status
            if (
                not isinstance(requested, list)
                or not requested
                or any(not isinstance(item, str) or not item for item in requested)
                or len(requested) != len(set(requested))
            ):
                raise ValueError("required_capabilities must be a nonempty unique list")
            if self._capability_assessor is None:
                raise RuntimeError("CAPABILITY_UNAVAILABLE: no task capability assessor")
            return {
                "project": status,
                "capabilities": self._capability_assessor(tuple(requested)),
            }
        if intent.kind is IntentKind.RESUME:
            return self._workflow.status(intent.project_id)
        if intent.kind is IntentKind.APPROVE:
            return self._approve(intent)
        if intent.kind is IntentKind.APPROVE_BUNDLE:
            if not intent.actor:
                raise ValueError("approval bundle requires an explicit actor")
            values = intent.payload.get("items")
            if not isinstance(values, list):
                raise ValueError("approval bundle requires items")
            if "rolling_parent" in intent.payload:
                from .workflow.rolling_trial import delegate

                return {"approvals": delegate(
                    self._workflow, intent.project_id, intent.payload["rolling_parent"], values
                )}
            return {
                "approvals": self._workflow.approve_bundle(
                    intent.project_id,
                    [ApprovalBundleItem.model_validate(value) for value in values],
                    intent.actor,
                )
            }
        raise RuntimeError(f"{intent.kind.value} is defined but no runtime operation is connected")

    def _approve(self, intent: UserIntent) -> object:
        approval = intent.approval
        assert approval is not None
        if approval.stage is ApprovalStage.DESIGN:
            if approval.artifact_version > 1:
                self._require_review(intent.project_id, "design", approval)
            return self._workflow.approve_design(
                intent.project_id,
                approval.artifact_hash,
                approval.actor,
                artifact_version=approval.artifact_version,
            )
        if approval.stage is ApprovalStage.PLAN:
            if approval.artifact_version > 1:
                self._require_review(intent.project_id, "plan", approval)
            return self._workflow.approve_plan(
                intent.project_id,
                approval.artifact_hash,
                approval.actor,
                artifact_version=approval.artifact_version,
            )
        if approval.stage is ApprovalStage.START:
            return self._workflow.authorize_start(
                intent.project_id,
                approval.actor,
                plan_version=approval.artifact_version,
                plan_hash=approval.artifact_hash,
            )
        if approval.stage is ApprovalStage.SUBMISSION:
            return self._workflow.approve_submission(
                intent.project_id,
                approval.artifact_version,
                approval.artifact_hash,
                approval.actor,
            )
        raise RuntimeError("action approval requires a loaded action contract")


    def _require_review(self, project_id, kind, approval):
        # Preserve legacy v1 entry points. Higher versions require a real review
        # or the exact already-recorded approval for an idempotent replay.
        if self._workflow.status(project_id).phase.value == kind + "_review":
            return
        prior = self._workflow.current_approval(project_id, approval.stage)
        if not prior or (prior.artifact_version, prior.artifact_hash) != (
            approval.artifact_version, approval.artifact_hash
        ):
            raise ValueError("approval requires the current pending review")


_SECRET_KEY = re.compile(
    r"(?i)(token|secret|password|passwd|passphrase|credential|private_key|api_key)"
)
_WINDOWS_PATH = re.compile(r"(?i)(?<![a-z0-9])[a-z]:[/\\]")
_POSIX_PRIVATE_PATH = re.compile(r"/(?:home|work|root|users|mnt)/")


def _sanitize(value: object) -> JsonValue:
    if isinstance(value, BaseModel):
        return _sanitize(value.model_dump(mode="json"))
    if isinstance(value, Path):
        return "[redacted-path]"
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, dict):
        cleaned: dict[str, JsonValue] = {}
        for key, item in value.items():
            name = str(key)
            cleaned[name] = "[redacted]" if _SECRET_KEY.search(name) else _sanitize(item)
        return cleaned
    if isinstance(value, (tuple, list, set)):
        return [_sanitize(item) for item in value]
    if isinstance(value, str):
        return _sanitize_string(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)


def _sanitize_string(value: str) -> str:
    if _WINDOWS_PATH.search(value) or _POSIX_PRIVATE_PATH.search(value):
        return "[redacted-path]"
    return value
