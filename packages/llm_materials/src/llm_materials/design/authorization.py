"""Non-MD authorization and conservative immutable budget events."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex
from llm_materials.contracts.decision import ResourceCost
from llm_materials.design.contracts import DesignContract
from llm_materials.execution.models import (
    ContextType,
    _validate_absolute_local_path,
    _validate_absolute_posix_path,
)
from llm_materials.knowledge.contracts import ArtifactRef, canonical_sha256
from llm_materials.workflow.approval import ApprovalError
from llm_materials.workflow.artifacts import ResearchArtifactType


class WorkspaceBinding(DesignContract):
    context_type: ContextType
    root: NonEmptyStr

    @model_validator(mode="after")
    def valid(self):
        if self.context_type is ContextType.LOCAL:
            _validate_absolute_local_path(self.root)
        else:
            _validate_absolute_posix_path(self.root)
        if self.root in ("/", "C:/", "C:\\"):
            raise ValueError("workspace cannot be filesystem root")
        return self


class DesignAuthorization(DesignContract):
    schema_version: Literal["design-authorization/1.0"] = "design-authorization/1.0"
    project_id: NonEmptyStr
    design_version: Annotated[int, Field(ge=1)]
    design_hash: Sha256Hex
    plan_version: Annotated[int, Field(ge=1)]
    plan_hash: Sha256Hex
    task_ref: ArtifactRef
    allowed_method_ids: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    environment_ref: ArtifactRef
    profile_ref: ArtifactRef
    workspace_binding: WorkspaceBinding
    max_rounds: Annotated[int, Field(ge=1)]
    max_attempts: Annotated[int, Field(ge=1)]
    max_tasks: Annotated[int, Field(ge=1)]
    resource_limit: ResourceCost
    stop_ref: ArtifactRef
    revoked: bool = False


class DesignScopeEvidence(DesignContract):
    schema_version: Literal["design-scope-evidence/1.0"] = "design-scope-evidence/1.0"
    task_ref: ArtifactRef
    action_id: NonEmptyStr
    round_id: NonEmptyStr
    method_id: NonEmptyStr
    input_refs: Annotated[tuple[ArtifactRef, ...], Field(min_length=1)]
    implementation_sha256: Sha256Hex
    environment_sha256: Sha256Hex
    profile_sha256: Sha256Hex
    resource_sha256: Sha256Hex
    manifest_version: Annotated[int, Field(ge=1)]
    manifest_hash: Sha256Hex
    output_rules_ref: ArtifactRef


def parse_authorization(value):
    from llm_materials.workflow.research_authorization import ResearchAuthorization

    if isinstance(value, DesignAuthorization):
        return value
    if isinstance(value, dict) and value.get("schema_version") == "design-authorization/1.0":
        return DesignAuthorization.model_validate(value)
    return ResearchAuthorization.model_validate(value)


def validate_scope_files(service, scope):
    from llm_materials.design.contracts import parse_task
    from llm_materials.execution.models import ExecutionProfile

    root = service.layout.project_dir(scope.project_id)
    if scope.revoked:
        raise ApprovalError("design scope is revoked")
    for ref in (scope.task_ref, scope.environment_ref, scope.profile_ref, scope.stop_ref):
        ref.resolve(root)
    task = parse_task(json.loads(scope.task_ref.resolve(root).read_text(encoding="utf8")))
    if task.project_id != scope.project_id or not set(scope.allowed_method_ids) <= set(
        task.method_ids
    ):
        raise ApprovalError("design task/method identity differs")
    profile = ExecutionProfile.model_validate_json(
        scope.profile_ref.resolve(root).read_text(encoding="utf8")
    )
    context = service.execution_context(scope.project_id)
    actual_root = (
        str(context.adapter.workspace_root.resolve())
        if profile.context_type is ContextType.LOCAL
        else profile.remote_root
    )
    expected_root = (
        str(Path(scope.workspace_binding.root).resolve())
        if profile.context_type is ContextType.LOCAL
        else scope.workspace_binding.root
    )
    if (
        context.adapter.profile != profile
        or actual_root != expected_root
        or profile.context_type != scope.workspace_binding.context_type
    ):
        raise ApprovalError("actual execution workspace/profile differs")
    return root, context


def validate_design_evidence(service: Any, active: Any, evidence: DesignScopeEvidence) -> Any:
    artifact, scope = active
    root, context = validate_scope_files(service, scope)
    if (
        evidence.task_ref != scope.task_ref
        or evidence.method_id not in scope.allowed_method_ids
        or evidence.environment_sha256 != scope.environment_ref.sha256
    ):
        raise ApprovalError("design evidence outside bound task/method/environment")
    if evidence.profile_sha256 != context.adapter.profile.config_hash:
        raise ApprovalError("execution profile changed")
    for ref in (*evidence.input_refs, evidence.output_rules_ref):
        ref.resolve(root)
    manifest = service.artifacts.read(
        scope.project_id, ResearchArtifactType.SUBMISSION, evidence.manifest_version
    )
    if manifest is None or manifest.content_hash != evidence.manifest_hash:
        raise ApprovalError("submission manifest changed")
    raw = manifest.content
    plan = service.artifacts.read(scope.project_id, ResearchArtifactType.PLAN, scope.plan_version)
    if (
        plan is None
        or plan.content_hash != scope.plan_hash
        or plan.content.get("design_implementation_sha256") != evidence.implementation_sha256
    ):
        raise ApprovalError("worker implementation differs from approved plan")
    bindings = dict(
        task=scope.task_ref.sha256,
        environment=evidence.environment_sha256,
        implementation=evidence.implementation_sha256,
        resources=evidence.resource_sha256,
        profile=evidence.profile_sha256,
        output_rules=evidence.output_rules_ref.sha256,
    )
    if (
        raw.get("design_bindings") != bindings
        or raw.get("action_id") != evidence.action_id
        or raw.get("round_id") != evidence.round_id
        or evidence.method_id not in raw.get("method_ids", [])
        or not set(raw.get("method_ids", [])) <= set(scope.allowed_method_ids)
    ):
        raise ApprovalError("frozen design bindings differ")
    from llm_materials.execution.dispatcher import execution_input_hash
    from llm_materials.execution.models import ExecutionTask

    tasks = [
        ExecutionTask.model_validate({k: v for k, v in t.items() if k != "execution_input_hash"})
        for t in raw.get("tasks", [])
    ]
    if not tasks:
        raise ApprovalError("actual tasks required")
    for task in tasks:
        work = (context.adapter.workspace_root / task.work_path).resolve()
        if (
            not work.is_relative_to(context.adapter.workspace_root.resolve())
            or task.execution_profile_hash != evidence.profile_sha256
            or execution_input_hash(work, task.forward_files) != task.input_hash
            or task.approval_hash != scope.plan_hash
        ):
            raise ApprovalError("task/source/profile/plan changed")
        if not context.ledger.attempts_for_task(task.task_id):
            raise ApprovalError("task not prepared in standard ledger")
    return manifest, tasks


class DesignBudgetService:
    def __init__(self, service):
        self.service = service

    def events(self, project_id):
        return [
            a
            for a in self.service._all(
                project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_USAGE
            )
            if a.content.get("schema_version") == "design-budget-entry/1.0"
        ]

    def reserve_design_action(self, scope, request, *, expected_revision):
        s = self.service
        with s._lock(scope.project_id):
            active = s.active(scope.project_id)
            if active is None or active[1] != scope:
                raise ApprovalError("approved design scope required")
            evidence = DesignScopeEvidence.model_validate(request["evidence"])
            manifest, tasks = validate_design_evidence(s, active, evidence)
            estimate = ResourceCost.model_validate(request["estimate"])
            if estimate != ResourceCost.model_validate(manifest.content["design_estimate"]):
                raise ApprovalError("estimate differs from frozen execution bounds")
            if not all(math.isfinite(v) for v in estimate.model_dump().values()):
                raise ApprovalError("finite budget required")
            all_events = self.events(scope.project_id)
            events = [a for a in all_events if a.content["scope_hash"] == active[0].content_hash]
            latest = {a.content["action_id"]: a for a in events}
            request_hash = canonical_sha256(request)
            if evidence.action_id in latest:
                old = latest[evidence.action_id]
                if old.content["request_hash"] != request_hash:
                    raise ApprovalError("action identity conflict")
                return old.content
            revision = (
                s.artifacts.next_version(
                    scope.project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_USAGE
                )
                - 1
            )
            if expected_revision != revision:
                raise ApprovalError("stale budget revision")
            if any(a.content["state"] in ("reserved", "unknown") for a in latest.values()):
                raise ApprovalError("earlier action pending or unknown")
            if (
                len(latest) + 1 > scope.max_attempts
                or len({a.content["round_id"] for a in latest.values()} | {evidence.round_id})
                > scope.max_rounds
                or sum(a.content["task_count"] for a in latest.values()) + len(tasks)
                > scope.max_tasks
            ):
                raise ApprovalError("design task/attempt/round budget exhausted")
            for key, limit in scope.resource_limit.model_dump().items():
                consumed = sum(a.content["charged"][key] for a in latest.values())
                if consumed + getattr(estimate, key) > limit:
                    raise ApprovalError("design resource budget exhausted: " + key)
            content = dict(
                schema_version="design-budget-entry/1.0",
                scope_hash=active[0].content_hash,
                action_id=evidence.action_id,
                round_id=evidence.round_id,
                sequence=len(events) + 1,
                state="reserved",
                manifest_hash=manifest.content_hash,
                estimate=estimate.model_dump(),
                reserved=estimate.model_dump(),
                charged=estimate.model_dump(),
                actual=None,
                accounting_ref=None,
                previous_entry_hash=events[-1].content_hash if events else None,
                request_hash=request_hash,
                task_count=len(tasks),
            )
            return s.artifacts.write_next(
                scope.project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_USAGE, content
            ).content

    def settle_design_action(self, project_id, action_id, receipt_ref, *, expected_revision):
        s = self.service
        with s._lock(project_id):
            active = s.active(project_id)
            if active is None:
                raise ApprovalError("approved scope required")
            events = [
                a
                for a in self.events(project_id)
                if a.content["scope_hash"] == active[0].content_hash
            ]
            old = next((a for a in reversed(events) if a.content["action_id"] == action_id), None)
            if old is None:
                raise ApprovalError("no reservation")
            import json

            root = s.layout.project_dir(project_id)
            raw = json.loads(receipt_ref.resolve(root).read_text(encoding="utf8"))
            if (
                raw.get("action_id") != action_id
                or raw.get("manifest_hash") != old.content["manifest_hash"]
            ):
                raise ApprovalError("accounting receipt identity differs")
            if old.content["accounting_ref"] == receipt_ref.model_dump(mode="json"):
                return old.content
            if (
                s.artifacts.next_version(
                    project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_USAGE
                )
                - 1
                != expected_revision
            ):
                raise ApprovalError("stale budget revision")
            # A user supplied cost is not trusted accounting: retain reservation until
            # the standard executor can supply complete scheduler resource evidence.
            standard = [
                a
                for a in s._all(project_id, ResearchArtifactType.EXECUTION_COLLECTION)
                if a.content.get("submission_hash") == old.content["manifest_hash"]
                and not a.content.get("diagnostics_only", False)
                and a.content.get("scheduler_state") == "FINISHED"
            ]
            state = "settled" if len(standard) == old.content["task_count"] else "unknown"
            content = {
                **old.content,
                "sequence": len(events) + 1,
                "state": state,
                "actual": None,
                "accounting_ref": receipt_ref.model_dump(mode="json"),
                "previous_entry_hash": events[-1].content_hash,
            }
            return s.artifacts.write_next(
                project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_USAGE, content
            ).content


def authorize_design_pending(service, active):
    from llm_materials.workflow.states import WorkflowPhase

    state = service.workflow.status(active[1].project_id)
    if state.phase is not WorkflowPhase.SUBMISSION_REVIEW:
        return None
    last = service.workflow.event_store.read(active[1].project_id)[-1]
    pending = last.payload.get("pending_approval", last.payload)
    matches = [
        a
        for a in service._all(active[1].project_id, ResearchArtifactType.SUBMISSION_SCOPE)
        if a.content.get("manifest_hash") == pending.get("artifact_hash")
    ]
    if not matches:
        raise ApprovalError("bound design evidence required")
    evidence = DesignScopeEvidence.model_validate(matches[-1].content)
    manifest, _ = validate_design_evidence(service, active, evidence)
    request = dict(
        evidence=evidence.model_dump(mode="json"), estimate=manifest.content["design_estimate"]
    )
    budget = DesignBudgetService(service)
    budget.reserve_design_action(
        active[1],
        request,
        expected_revision=service.artifacts.next_version(
            active[1].project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_USAGE
        )
        - 1,
    )
    return service.workflow.approve_submission(
        active[1].project_id,
        evidence.manifest_version,
        evidence.manifest_hash,
        "research-authorization:" + active[0].content_hash,
    )
