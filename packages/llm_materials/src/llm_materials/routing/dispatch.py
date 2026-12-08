"""Create bounded requests for the Codex collaboration surface."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from filelock import FileLock
from pydantic import Field, field_validator, model_validator

from ..config.models import ReasoningEffort
from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from ..workflow.approval import content_hash
from .co_research import HostInvocationEvidence
from .co_research_policy import FrozenModelBinding
from .codex_policy import (
    CodexModelPolicy,
    ExecutionNode,
    ModelTier,
    Persona,
    ScientificRole,
    needs_model_binding,
)


class ScientificTaskSpec(StrictContract):
    task_id: NonEmptyStr
    role: ScientificRole
    model_binding: FrozenModelBinding | None = Field(default=None, exclude_if=lambda v: v is None)
    prompt: NonEmptyStr
    allowed_paths: tuple[NonEmptyStr, ...] = ()
    read_only: bool = True
    expected_contract: NonEmptyStr
    parent_artifact_refs: tuple[NonEmptyStr, ...] = ()
    dependencies: tuple[NonEmptyStr, ...] = ()
    execution_scope_ref: NonEmptyStr | None = None
    execution_manifest_hash: Sha256Hex | None = None

    @field_validator("allowed_paths")
    @classmethod
    def paths_are_publicly_safe(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        for value in values:
            path = PurePosixPath(value.replace("\\", "/"))
            if (
                path.is_absolute()
                or ".." in path.parts
                or ".local" in path.parts
                or re.match(r"^[A-Za-z]:", value)
            ):
                raise ValueError("allowed path must be relative and non-private")
        return values


class CodexDispatchRequest(StrictContract):
    dispatch_id: NonEmptyStr
    task_id: NonEmptyStr
    role: ScientificRole
    model_binding: FrozenModelBinding | None = Field(default=None, exclude_if=lambda v: v is None)
    model: NonEmptyStr
    reasoning_effort: ReasoningEffort
    bounded_prompt: NonEmptyStr
    allowed_paths: tuple[NonEmptyStr, ...]
    read_only: bool
    expected_contract: NonEmptyStr
    parent_artifact_refs: tuple[NonEmptyStr, ...]
    cannot_approve_or_submit: bool = True
    execution_scope_ref: NonEmptyStr | None = None
    execution_manifest_hash: Sha256Hex | None = None

    @field_validator("allowed_paths")
    @classmethod
    def paths_are_publicly_safe(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return ScientificTaskSpec.paths_are_publicly_safe(values)

    @model_validator(mode="after")
    def require_scope_pair(self) -> CodexDispatchRequest:
        if (self.execution_scope_ref is None) != (self.execution_manifest_hash is None):
            raise ValueError("execution handoff needs both scope reference and exact manifest hash")
        binding = self.model_binding
        if needs_model_binding(self.role) and binding is None:
            raise ValueError("new model role requires a frozen binding")
        if binding is not None:
            if self.expected_contract == "lead-engineering-output-v1":
                raise ValueError("bound research delegates cannot use the legacy engineer contract")
            if (self.role, self.model, self.reasoning_effort) != (
                binding.delegation.role,
                binding.cli.model,
                binding.cli.effort,
            ):
                raise ValueError("dispatch route differs from frozen binding")
            if binding.delegation.persona == Persona.INDEPENDENT_EVALUATION and (
                {author.artifact_ref for author in binding.reviewed}
                != set(self.parent_artifact_refs)
                or len({author.artifact_ref for author in binding.reviewed})
                != len(binding.reviewed)
            ):
                raise ValueError("actual identities required for all reviewed artifacts")
        if not self.cannot_approve_or_submit:
            raise ValueError("technical role cannot authorize or directly submit computation")
        if not self.read_only and not self.allowed_paths:
            raise ValueError("technical writes require bounded project-relative paths")
        return self


class DispatchPlan(StrictContract):
    execution_nodes: tuple[ExecutionNode, ...] = Field(default=(), exclude_if=lambda v: not v)
    root_task_ids: tuple[NonEmptyStr, ...]
    batches: tuple[tuple[CodexDispatchRequest, ...], ...]
    pending_approval_task_ids: tuple[NonEmptyStr, ...] = ()


class DispatchPlanningError(ValueError):
    pass


def plan_codex_dispatch(
    tasks: tuple[ScientificTaskSpec | ExecutionNode, ...],
    policy: CodexModelPolicy,
    *,
    root_context: tuple[str, ...],
) -> DispatchPlan:
    context = "\n".join(root_context)
    if len(context) > 3000:
        raise DispatchPlanningError("CONTEXT_BUDGET_EXCEEDED")
    if re.search(r"(?i)(api[_-]?key|private[_-]?key|BEGIN .* PRIVATE KEY|config\.json)", context):
        raise DispatchPlanningError("PRIVATE_CONTEXT_FORBIDDEN")
    root_ids: list[str] = []
    pending: list[str] = []
    requests: list[tuple[CodexDispatchRequest, bool]] = []
    system_nodes = tuple(task for task in tasks if isinstance(task, ExecutionNode))
    model_tasks = tuple(task for task in tasks if isinstance(task, ScientificTaskSpec))
    routine_count = sum(policy.resolve(item.role).tier is ModelTier.ROUTINE for item in model_tasks)
    for item in model_tasks:
        binding = item.model_binding
        if binding is not None:
            if binding.delegation.role != item.role:
                raise DispatchPlanningError("DELEGATION_ROLE_MISMATCH")
            route = policy.resolve_delegation(
                binding.delegation,
                requested_model=binding.cli.model,
                requested_effort=binding.cli.effort,
            )
        elif needs_model_binding(item.role):
            raise DispatchPlanningError("MODEL_BINDING_REQUIRED")
        else:
            route = policy.resolve(item.role)
        if route.approval_required:
            pending.append(item.task_id)
            continue
        if route.tier is ModelTier.ROOT or (route.tier is ModelTier.ROUTINE and routine_count == 1):
            root_ids.append(item.task_id)
            continue
        prompt = item.prompt + (f"\n\nSelected context:\n{context}" if context else "")
        if len(prompt) > 4000:
            raise DispatchPlanningError("PROMPT_BUDGET_EXCEEDED")
        request = CodexDispatchRequest(
            dispatch_id=_dispatch_id(item, route.desired_model, route.desired_effort.value),
            task_id=item.task_id,
            role=item.role,
            model_binding=binding,
            model=route.desired_model,
            reasoning_effort=route.desired_effort,
            bounded_prompt=prompt,
            allowed_paths=item.allowed_paths,
            read_only=item.read_only,
            expected_contract=item.expected_contract,
            parent_artifact_refs=item.parent_artifact_refs,
            execution_scope_ref=item.execution_scope_ref,
            execution_manifest_hash=item.execution_manifest_hash,
        )
        parallel_safe = item.read_only and not item.dependencies
        requests.append((request, parallel_safe))
    batches: list[tuple[CodexDispatchRequest, ...]] = []
    parallel: list[CodexDispatchRequest] = []
    cap = policy.config.max_parallel_workers
    for request, safe in requests:
        if not safe:
            if parallel:
                batches.extend(_chunks(parallel, cap))
                parallel = []
            batches.append((request,))
        else:
            parallel.append(request)
    if parallel:
        batches.extend(_chunks(parallel, cap))
    return DispatchPlan(
        execution_nodes=system_nodes,
        root_task_ids=tuple(root_ids),
        batches=tuple(batches),
        pending_approval_task_ids=tuple(pending),
    )


def _chunks(
    requests: list[CodexDispatchRequest], cap: int
) -> list[tuple[CodexDispatchRequest, ...]]:
    return [tuple(requests[index : index + cap]) for index in range(0, len(requests), cap)]


class CodexDispatchResult(StrictContract):
    dispatch_id: NonEmptyStr
    task_id: NonEmptyStr
    actual_model: NonEmptyStr
    actual_effort: ReasoningEffort
    expected_contract: NonEmptyStr
    output: dict[str, object]

    # Legacy callers can still submit schema-checked output without claiming identity.
    host_evidence: HostInvocationEvidence | None = None


class DispatchLedger:
    """Idempotent intent/result persistence around the external Codex spawn surface."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def record_plan(self, project_id: str, plan: DispatchPlan) -> None:
        lock = self._path(project_id, "dispatch-lock").with_suffix(".lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(lock):
            self._record_plan(project_id, plan)

    def _record_plan(self, project_id: str, plan: DispatchPlan) -> None:
        for batch in plan.batches:
            for request in batch:
                path = self._path(project_id, request.dispatch_id)
                payload = {"status": "pending", "request": request.model_dump(mode="json")}
                if path.exists():
                    existing = json.loads(path.read_text(encoding="utf-8"))
                    if (
                        CodexDispatchRequest.model_validate(existing.get("request")).model_dump(
                            mode="json"
                        )
                        != payload["request"]
                    ):
                        raise DispatchPlanningError("DISPATCH_ID_CONFLICT")
                    continue
                _atomic_json(path, payload)

    def pending(self, project_id: str) -> tuple[CodexDispatchRequest, ...]:
        self._path(project_id, "validation")
        directory = self.root / project_id / "routing" / "dispatches"
        if not directory.is_dir():
            return ()
        requests: list[CodexDispatchRequest] = []
        for path in sorted(directory.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("status") == "pending":
                requests.append(CodexDispatchRequest.model_validate(payload["request"]))
        return tuple(requests)

    def observe_host(
        self, project_id: str, dispatch_id: str, observation: dict[str, object]
    ) -> None:
        """Project a persisted host handoff into the existing ledger; never spawn here."""
        lock = self._path(project_id, "dispatch-lock").with_suffix(".lock")
        with FileLock(lock):
            path = self._path(project_id, dispatch_id)
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload["request"] != observation["request"]:
                raise DispatchPlanningError("DISPATCH_ID_CONFLICT")
            payload.update(status=observation["status"], host_observation=observation)
            _atomic_json(path, payload)

    def require_frozen_request(self, project_id: str, request: CodexDispatchRequest) -> None:
        path = self._path(project_id, request.dispatch_id)
        if not path.is_file():
            raise DispatchPlanningError("DISPATCH_INTENT_MISSING")
        payload = json.loads(path.read_text(encoding="utf-8"))
        frozen = CodexDispatchRequest.model_validate(payload.get("request"))
        if frozen != request:
            raise DispatchPlanningError("DISPATCH_ID_CONFLICT")

    def complete(
        self,
        project_id: str,
        result: CodexDispatchResult,
        *,
        validator: Callable[[dict[str, object]], bool],
    ) -> None:
        lock = self._path(project_id, "dispatch-lock").with_suffix(".lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(lock):
            self._complete(project_id, result, validator=validator)

    def _complete(
        self,
        project_id: str,
        result: CodexDispatchResult,
        *,
        validator: Callable[[dict[str, object]], bool],
    ) -> None:
        path = self._path(project_id, result.dispatch_id)
        if not path.is_file():
            raise DispatchPlanningError("DISPATCH_INTENT_MISSING")
        payload = json.loads(path.read_text(encoding="utf-8"))
        request = CodexDispatchRequest.model_validate(payload["request"])
        if (
            request.task_id != result.task_id
            or request.model != result.actual_model
            or request.reasoning_effort != result.actual_effort
            or request.expected_contract != result.expected_contract
            or not validator(result.output)
        ):
            raise DispatchPlanningError("DISPATCH_RESULT_INVALID")
        evidence = result.host_evidence
        if evidence is not None and (
            evidence.project_id != project_id
            or evidence.dispatch_id != request.dispatch_id
            or evidence.task_id != request.task_id
            or evidence.requested_model != request.model
            or evidence.actual_model != result.actual_model
            or evidence.requested_effort != request.reasoning_effort.value
            or evidence.actual_effort != result.actual_effort.value
            or evidence.expected_contract != request.expected_contract
            or evidence.output_hash != content_hash(result.output)
        ):
            raise DispatchPlanningError("DISPATCH_EVIDENCE_BINDING_INVALID")
        binding = request.model_binding
        if binding is not None and evidence is not None:
            if (
                evidence.actual_host_id != binding.cli.host_id
                or evidence.host_identity_sha256 != binding.cli.host_identity_sha256
            ):
                raise DispatchPlanningError("DISPATCH_HOST_BINDING_INVALID")
            binding.require_independent(
                evidence.actual_model, evidence.actual_host_id, evidence.host_identity_sha256
            )
        if payload.get("status") in {"completed", "returned_unverified"}:
            if CodexDispatchResult.model_validate(payload.get("result")).model_dump(
                mode="json"
            ) != result.model_dump(mode="json"):
                raise DispatchPlanningError("DISPATCH_RESULT_CONFLICT")
            return
        # Schema and matching requested values alone do not establish host identity.
        payload.update(status="returned_unverified", result=result.model_dump(mode="json"))
        _atomic_json(path, payload)

    def _path(self, project_id: str, dispatch_id: str) -> Path:
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", project_id) is None:
            raise DispatchPlanningError("INVALID_PROJECT_ID")
        if re.fullmatch(r"[A-Za-z0-9._-]+", dispatch_id) is None or dispatch_id in {".", ".."}:
            raise DispatchPlanningError("INVALID_DISPATCH_ID")
        return self.root / project_id / "routing" / "dispatches" / f"{dispatch_id}.json"


def _dispatch_id(task: ScientificTaskSpec, model: str, effort: str) -> str:
    payload: dict[str, object] = {
        "task_id": task.task_id,
        "role": task.role.value,
        "prompt": task.prompt,
        "model": model,
        "effort": effort,
        "contract": task.expected_contract,
        "parents": task.parent_artifact_refs,
    }
    if task.model_binding is not None:
        payload["model_binding"] = task.model_binding.model_dump(mode="json")
    if task.execution_scope_ref is not None or task.execution_manifest_hash is not None:
        payload.update(
            execution_scope_ref=task.execution_scope_ref,
            execution_manifest_hash=task.execution_manifest_hash,
        )
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return f"dispatch-{hashlib.sha256(canonical.encode()).hexdigest()[:24]}"


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, ensure_ascii=False, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
