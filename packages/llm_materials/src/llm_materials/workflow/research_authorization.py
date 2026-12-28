"""Optional bounded research authorization over real, frozen submission manifests.

Preparation adapters supply scope facts and existing check receipts. This service
does not infer scientific parameters from scripts or accept LLM approval claims.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Annotated, Literal

from filelock import FileLock
from pydantic import Field, JsonValue, TypeAdapter, ValidationError, model_validator

from llm_materials.contracts.common import NonEmptyStr, NumericRange, Sha256Hex, StrictContract
from llm_materials.contracts.decision import ResourceCost
from llm_materials.contracts.execution import ApprovalStage
from llm_materials.execution.dispatcher import (
    DPDispatcherAdapter,
    RemoteRootRegistry,
    execution_task_hash,
)
from llm_materials.execution.ledger import ExecutionLedger
from llm_materials.execution.models import ContextType, ExecutionProfile, NormalizedExecutionState
from llm_materials.execution.strategy import ExecutionStrategyRequest

from .approval import ApprovalError, content_hash
from .artifacts import CheckReceipt, ResearchArtifact, ResearchArtifactType
from .events import EventType, make_event
from .rolling_trial import RollingPolicy
from .service import WorkflowService
from .states import WorkflowPhase

NonEmptyHashes = Annotated[dict[NonEmptyStr, Sha256Hex], Field(min_length=1)]


def _hash_mapping(value: object) -> dict[str, str]:
    try:
        return TypeAdapter(NonEmptyHashes).validate_python(value, strict=True)
    except ValidationError as exc:
        raise ApprovalError("persisted hash mapping is invalid") from exc


def _positive_integer(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ApprovalError("persisted version or task count is invalid")
    return value


def _cost_mapping(value: object) -> dict[str, float]:
    try:
        return TypeAdapter(
            dict[str, Annotated[float, Field(ge=0, allow_inf_nan=False)]]
        ).validate_python(value, strict=True)
    except ValidationError as exc:
        raise ApprovalError("persisted resource cost is invalid") from exc


class ResearchStageRule(StrictContract):
    stage_id: NonEmptyStr
    bindings: NonEmptyHashes
    generation_rule_hash: Sha256Hex
    execution_strategy: ExecutionStrategyRequest
    fixed_parameters: dict[NonEmptyStr, JsonValue] = Field(default_factory=dict)
    parameter_bounds: dict[NonEmptyStr, NumericRange] = Field(default_factory=dict)
    source_hashes: dict[NonEmptyStr, Sha256Hex] = Field(default_factory=dict)
    prerequisites: tuple[NonEmptyStr, ...] = ()
    required_checks: Annotated[dict[NonEmptyStr, NonEmptyStr], Field(min_length=1)]
    completion_checker: NonEmptyStr
    completion_checker_version: NonEmptyStr
    max_tasks: Annotated[int, Field(ge=1)]
    cost_per_task: ResourceCost

    @model_validator(mode="after")
    def validate_rule(self) -> ResearchStageRule:
        required = {
            "potential_hash",
            "mapping_hash",
            "recipe_hash",
            "profile_hash",
            "model_contract_hash",
            "resource_hash",
        }
        if not required <= self.bindings.keys():
            raise ValueError("scope must freeze model, mapping, method, profile and resources")
        if self.fixed_parameters.keys() & self.parameter_bounds.keys():
            raise ValueError("a parameter cannot be both fixed and bounded")
        if not self.source_hashes and not self.prerequisites:
            raise ValueError("initial stage must freeze structure/source hashes")
        if len(set(self.prerequisites)) != len(self.prerequisites):
            raise ValueError("duplicate prerequisites")
        values = list(self.cost_per_task.model_dump().values())
        values.extend(
            value
            for bound in self.parameter_bounds.values()
            for value in (bound.minimum, bound.maximum)
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("scope costs and parameter limits must be finite")
        return self


class TrialWindow(StrictContract):
    rolling: RollingPolicy | None = Field(default=None, exclude_if=lambda v: v is None)
    trial_id: NonEmptyStr
    duration_seconds: int = Field(ge=1, strict=True)
    task_limit: int = Field(ge=1, strict=True)
    slot_limit: int = Field(ge=1, strict=True)


def execution_epoch(adapter) -> int:
    """Use the bound machine clock. Never silently substitute client time for SSH."""
    import time

    if adapter.profile.context_type == ContextType.LOCAL:
        return int(time.time())
    if adapter.profile.context_type is not ContextType.SSH:
        raise ApprovalError("unsupported trial clock")
    from dpdispatcher.contexts.ssh_context import SSHSession

    session = SSHSession(**adapter._machine_dict()["remote_profile"])
    try:
        session.ensure_alive()
        _, stdout, _ = session.exec_command("date -u +%s")
        stdout.channel.settimeout(12)
        value = stdout.read(32).strip()
        if stdout.channel.recv_exit_status() or not value.isdigit() or len(value) != 10:
            raise ApprovalError("invalid SSH trial clock")
        return int(value)
    finally:
        session.close()


class ResearchAuthorization(StrictContract):
    trial_window: TrialWindow | None = Field(default=None, exclude_if=lambda v: v is None)

    project_id: NonEmptyStr
    design_version: Annotated[int, Field(ge=1)]
    design_hash: Sha256Hex
    plan_version: Annotated[int, Field(ge=1)]
    plan_hash: Sha256Hex
    remote_root: NonEmptyStr
    stages: Annotated[tuple[ResearchStageRule, ...], Field(min_length=1)]
    max_tasks: Annotated[int, Field(ge=1)]
    budget: ResourceCost
    # These stop conditions are mandatory; failures never imply retry authority.
    stop_on_failure: Literal[True] = True
    stop_on_unknown_state: Literal[True] = True

    @model_validator(mode="after")
    def validate_scope(self) -> ResearchAuthorization:
        if self.trial_window:
            if self.max_tasks > self.trial_window.task_limit:
                raise ValueError("scope exceeds trial task limit")
            for stage in self.stages:
                strategy = stage.execution_strategy
                if (
                    strategy.mode != "sliding_window"
                    or not strategy.max_unfinished
                    or strategy.max_unfinished > self.trial_window.slot_limit
                ):
                    raise ValueError("timed trial requires a bounded sliding window")
        root = PurePosixPath(self.remote_root)
        if (
            not root.is_absolute()
            or str(root) != self.remote_root
            or root == PurePosixPath("/")
            or ".." in root.parts
            or "\\" in self.remote_root
        ):
            raise ValueError("remote_root must be a normalized, non-root POSIX directory")
        seen: set[str] = set()
        if not all(math.isfinite(value) for value in self.budget.model_dump().values()):
            raise ValueError("scope budget must be finite")
        for stage in self.stages:
            if stage.stage_id in seen or not set(stage.prerequisites) <= seen:
                raise ValueError("stages must be unique and ordered after their prerequisites")
            seen.add(stage.stage_id)
        return self


class SubmissionScopeEvidence(StrictContract):
    manifest_version: Annotated[int, Field(ge=1)]
    manifest_hash: Sha256Hex
    stage_id: NonEmptyStr
    bindings: NonEmptyHashes
    generation_rule_hash: Sha256Hex
    parameters: dict[NonEmptyStr, JsonValue]
    input_hashes: NonEmptyHashes
    work_directories: Annotated[dict[NonEmptyStr, NonEmptyStr], Field(min_length=1)]
    source_hashes: NonEmptyHashes
    check_ids: Annotated[tuple[Sha256Hex, ...], Field(min_length=1)]

    def facts_hash(self) -> str:
        return content_hash(self.model_dump(mode="json", exclude={"check_ids"}))


@dataclass(frozen=True)
class ResearchExecutionContext:
    ledger: ExecutionLedger
    adapter: DPDispatcherAdapter


class ResearchAuthorizationService:
    def __init__(
        self,
        workflow: WorkflowService,
        context_provider: Callable[[str], ResearchExecutionContext] | None = None,
    ) -> None:
        self.workflow = workflow
        self.artifacts = workflow.artifacts
        self.layout = workflow.event_store.layout
        self.context_provider = context_provider

    def execution_context(self, project_id: str) -> ResearchExecutionContext:
        """Resolve the existing execution ledger and adapter without submitting work."""
        if self.context_provider is not None:
            return self.context_provider(project_id)
        path = self.layout.project_dir(project_id) / "execution-context.json"
        if not path.is_file():
            raise ApprovalError(
                "execution-context.json is required to verify the actual task ledger"
            )
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            base = path.parent
            workspace = (base / raw["workspace_root"]).resolve()
            ledger_path = (base / raw["ledger_path"]).resolve()
            profile_path = (base / raw["profile_path"]).resolve()
            if not workspace.is_dir() or not ledger_path.is_file() or not profile_path.is_file():
                raise ApprovalError("configured execution context is incomplete")
            profile = ExecutionProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))
            registry = None
            if profile.context_type is ContextType.SSH:
                registry_path = (base / raw["root_registry_path"]).resolve()
                if not (registry_path / "remote-root-bindings.json").is_file():
                    raise ApprovalError("existing SSH remote-root registry is required")
                registry = RemoteRootRegistry(registry_path)
                registry.require_claim(project_id, profile)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ApprovalError(
                "configured execution context cannot be read or is invalid"
            ) from exc
        return ResearchExecutionContext(
            ExecutionLedger(ledger_path),
            DPDispatcherAdapter(workspace, profile, project_id=project_id, root_registry=registry),
        )

    def _lock(self, project_id: str) -> FileLock:
        directory = self.layout.project_dir(project_id)
        directory.mkdir(parents=True, exist_ok=True)
        return FileLock(directory / ".research-authorization.lock", timeout=10, is_singleton=True)

    def _all(self, project_id: str, kind: ResearchArtifactType) -> list[ResearchArtifact]:
        return [
            item
            for version in range(1, self.artifacts.next_version(project_id, kind))
            if (item := self.artifacts.read(project_id, kind, version)) is not None
        ]

    def _lineage(self, scope: ResearchAuthorization) -> None:
        for stage, version, digest in (
            (ApprovalStage.DESIGN, scope.design_version, scope.design_hash),
            (ApprovalStage.PLAN, scope.plan_version, scope.plan_hash),
        ):
            approval = self.workflow.current_approval(scope.project_id, stage)
            if approval is None or (approval.artifact_version, approval.artifact_hash) != (
                version,
                digest,
            ):
                raise ApprovalError("research authorization no longer matches approved design/plan")
            kind = ResearchArtifactType(stage.value)
            source = self.artifacts.read(scope.project_id, kind, version)
            if source is None or source.content_hash != digest:
                raise ApprovalError("approved design/plan artifact is missing or changed")

    def prepare(self, scope: ResearchAuthorization) -> ResearchArtifact:
        self._lineage(scope)
        from llm_materials.design.authorization import DesignAuthorization, validate_scope_files

        if isinstance(scope, DesignAuthorization):
            validate_scope_files(self, scope)
        with self._lock(scope.project_id):
            data = scope.model_dump(mode="json")
            prior = self._all(scope.project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION)
            if prior and prior[-1].content_hash == content_hash(data):
                return prior[-1]
            return self.artifacts.write_next(
                scope.project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION, data
            )

    def decide(
        self, project_id: str, version: int, digest: str, actor: str, *, revoke: bool = False,
        rolling_parent: str | None = None, hto_confirmation: str | None = None,
    ) -> ResearchArtifact:
        with self._lock(project_id):
            artifact = self.artifacts.read(
                project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION, version
            )
            if artifact is None or artifact.content_hash != digest or not actor.strip():
                raise ApprovalError("research authorization identity or actor is invalid")
            from llm_materials.design.authorization import parse_authorization

            scope = parse_authorization(artifact.content)
            if not revoke:
                self._lineage(scope)
            decision: dict[str, JsonValue] = {
                "scope_version": version,
                "scope_hash": digest,
                "actor": actor,
                "status": "revoked" if revoke else "approved",
            }
            prior = self._all(project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_DECISION)
            trial = getattr(scope, "trial_window", None)
            if hto_confirmation is not None and (not rolling_parent or revoke):
                raise ApprovalError("HTO requires a new rolling child")
            if rolling_parent is not None and (revoke or not getattr(trial, "rolling", None)):
                raise ApprovalError("rolling delegation requires a rolling window")
            if getattr(trial, "rolling", None) and not revoke:
                from .rolling_trial import decision as rolling_decision

                if prior and prior[-1].content.get("scope_hash") == digest and (
                    prior[-1].content.get("status") == "approved"
                ):
                    return prior[-1]
                decision["actor"] = rolling_decision(self, scope, rolling_parent, actor, record=decision, confirmation=hto_confirmation)
                if rolling_parent:
                    decision["parent_scope_hash"] = rolling_parent
            if trial and not revoke:
                original = next(
                    (d.content for d in prior if d.content.get("trial_id") == trial.trial_id), None
                )
                if original is None:
                    start = execution_epoch(self.execution_context(project_id).adapter)
                else:
                    if original["trial_policy_hash"] != content_hash(trial.model_dump(mode="json")):
                        raise ApprovalError("trial limits cannot change across scopes")
                    start = _positive_integer(original["activated_epoch"])
                decision.update(
                    trial_id=trial.trial_id,
                    activated_epoch=start,
                    deadline_epoch=start + trial.duration_seconds,
                    trial_policy_hash=content_hash(trial.model_dump(mode="json")),
                )
            approval = self.workflow._approval_lineage(project_id).get(ApprovalStage.SUBMISSION)
            recorded = (
                prior[-1]
                if prior and prior[-1].content == decision
                else self.artifacts.write_next(
                    project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_DECISION, decision
                )
            )
            if (
                approval is not None
                and approval.actor.startswith("research-authorization:")
                and (revoke or approval.actor != f"research-authorization:{digest}")
            ):
                state = self.workflow.status(project_id)
                if state.phase is WorkflowPhase.READY_TO_SUBMIT:
                    self.workflow.event_store.append(
                        make_event(
                            project_id,
                            state.revision + 1,
                            EventType.SUBMISSION_AUTHORIZATION_REVOKED,
                            actor,
                            {
                                "pending_approval": {
                                    "artifact_type": "submission",
                                    "artifact_version": approval.artifact_version,
                                    "artifact_hash": approval.artifact_hash,
                                }
                            },
                            previous_hash=state.last_event_hash,
                        ),
                        expected_revision=state.revision,
                    )
            return recorded

    def active(self, project_id: str) -> tuple[ResearchArtifact, ResearchAuthorization] | None:
        decisions = self._all(project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_DECISION)
        if not decisions or decisions[-1].content["status"] != "approved":
            return None
        decision = decisions[-1].content
        artifact = self.artifacts.read(
            project_id,
            ResearchArtifactType.RESEARCH_AUTHORIZATION,
            _positive_integer(decision["scope_version"]),
        )
        if artifact is None or artifact.content_hash != decision["scope_hash"]:
            raise ApprovalError("approved research authorization is unavailable")
        from llm_materials.design.authorization import parse_authorization

        scope = parse_authorization(artifact.content)
        if scope.project_id != project_id:
            raise ApprovalError("research authorization belongs to a different project")
        self._lineage(scope)
        return artifact, scope

    def _check(self, project_id: str, check_id: str) -> CheckReceipt:
        directory = self.layout.project_dir(project_id) / "artifacts" / "checks" / check_id[:24]
        files = sorted(directory.glob("v*.json"))
        if not files:
            raise ApprovalError("required check receipt is missing")
        receipt = CheckReceipt.model_validate_json(files[-1].read_text(encoding="utf-8"))
        expected = content_hash(
            {
                "check_name": receipt.check_name,
                "dependency_hashes": receipt.dependency_hashes,
                "checker_version": receipt.checker_version,
            }
        )
        if receipt.check_id != check_id or expected != check_id or receipt.status != "passed":
            raise ApprovalError("required check is failed or has conflicting identity")
        return receipt

    def bind_submission(
        self, project_id: str, evidence: SubmissionScopeEvidence
    ) -> ResearchArtifact:
        """Called by preparation after its real validators have persisted check receipts."""
        with self._lock(project_id):
            active = self.active(project_id)
            if active is None:
                raise ApprovalError("explicit research authorization is required")
            from llm_materials.design.authorization import (
                DesignScopeEvidence,
                validate_design_evidence,
            )

            if isinstance(evidence, DesignScopeEvidence):
                validate_design_evidence(self, active, evidence)
            else:
                self._validate(active, evidence)
            prior = self._all(project_id, ResearchArtifactType.SUBMISSION_SCOPE)
            data = evidence.model_dump(mode="json")
            for item in prior:
                if item.content.get("manifest_hash") == evidence.manifest_hash:
                    if item.content != data:
                        raise ApprovalError("submission scope facts changed for a frozen manifest")
                    return item
            return self.artifacts.write_next(
                project_id, ResearchArtifactType.SUBMISSION_SCOPE, data
            )

    def _validate(
        self,
        active: tuple[ResearchArtifact, ResearchAuthorization],
        evidence: SubmissionScopeEvidence,
    ) -> ResearchStageRule:
        artifact, scope = active
        stage = next((item for item in scope.stages if item.stage_id == evidence.stage_id), None)
        if stage is None:
            raise ApprovalError("stage is outside the approved research scope")
        manifest = self.artifacts.read(
            scope.project_id, ResearchArtifactType.SUBMISSION, evidence.manifest_version
        )
        if manifest is None or manifest.content_hash != evidence.manifest_hash:
            raise ApprovalError("actual submission manifest is missing or changed")
        # Validate directly against actual frozen tasks, not just declared scope metadata.
        raw_tasks = manifest.content.get("tasks")
        if not isinstance(raw_tasks, list) or not raw_tasks:
            raise ApprovalError("submission adapter must expose its real task list")
        task_hashes: dict[str, str] = {}
        for task in raw_tasks:
            if not isinstance(task, dict):
                raise ApprovalError("invalid manifest task")
            identifier = task.get("task_id")
            digest = task.get("execution_input_hash") or task.get("input_hash")
            if not isinstance(identifier, str) or not isinstance(digest, str):
                raise ApprovalError("each manifest task needs an input hash and task ID")
            if identifier in task_hashes:
                raise ApprovalError("duplicate manifest task ID")
            task_hashes[identifier] = digest
        if task_hashes != evidence.input_hashes or len(task_hashes) > stage.max_tasks:
            raise ApprovalError("task count or actual input hashes exceed approved scope")
        if manifest.content.get("stage") != evidence.stage_id:
            raise ApprovalError("manifest stage does not match authorization")
        if (
            manifest.content.get("bindings") != stage.bindings
            or evidence.bindings != stage.bindings
            or evidence.generation_rule_hash != stage.generation_rule_hash
            or manifest.content.get("execution_strategy")
            != stage.execution_strategy.model_dump(mode="json")
        ):
            raise ApprovalError("model, mapping, method, resources or generation rule changed")
        if set(evidence.parameters) != set(stage.fixed_parameters) | set(stage.parameter_bounds):
            raise ApprovalError("parameter names differ from approved scope")
        for key, value in stage.fixed_parameters.items():
            if content_hash(evidence.parameters[key]) != content_hash(value):
                raise ApprovalError(f"fixed parameter changed: {key}")
        for key, limits in stage.parameter_bounds.items():
            value = evidence.parameters[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not limits.minimum <= value <= limits.maximum
            ):
                raise ApprovalError(f"parameter outside approved range: {key}")
        if set(evidence.work_directories) != set(task_hashes):
            raise ApprovalError("work directories must cover every task exactly")
        for directory in evidence.work_directories.values():
            path = PurePosixPath(directory)
            if (
                str(path) != directory
                or ".." in path.parts
                or "\\" in directory
                or not path.is_relative_to(PurePosixPath(scope.remote_root))
            ):
                raise ApprovalError("task work directory leaves approved remote root")
        sources = dict(stage.source_hashes)
        usages = self._usages(scope.project_id, artifact.content_hash)
        completions = self._all(scope.project_id, ResearchArtifactType.STAGE_COMPLETION)
        for prerequisite in stage.prerequisites:
            prior = [item for item in usages if item.content["stage_id"] == prerequisite]
            if not prior:
                raise ApprovalError("prerequisite stage has not been authorized")
            completed = [
                item
                for item in completions
                if item.content["manifest_hash"] == prior[-1].content["manifest_hash"]
            ]
            if not completed:
                raise ApprovalError("prerequisite outputs have not passed acceptance")
            completion = completed[-1].content
            checker = self._check(scope.project_id, str(completion["check_id"]))
            previous_rule = next(item for item in scope.stages if item.stage_id == prerequisite)
            if (
                checker.check_name != previous_rule.completion_checker
                or checker.checker_version != previous_rule.completion_checker_version
                or checker.dependency_hashes.get("scope") != artifact.content_hash
                or checker.dependency_hashes.get("manifest") != prior[-1].content["manifest_hash"]
                or checker.dependency_hashes.get("outputs") != content_hash(completion["outputs"])
            ):
                raise ApprovalError("prerequisite output evidence changed")
            for key, source_hash in _hash_mapping(completion["outputs"]).items():
                if key in sources and sources[key] != source_hash:
                    raise ApprovalError("source identity conflicts across prerequisite stages")
                sources[key] = source_hash
        if sources != evidence.source_hashes:
            raise ApprovalError("source outputs differ from approved or accepted sources")
        receipts = [self._check(scope.project_id, item) for item in evidence.check_ids]
        by_name = {item.check_name: item for item in receipts}
        if len(by_name) != len(receipts):
            raise ApprovalError("duplicate check names")
        for name, version in stage.required_checks.items():
            receipt = by_name.get(name)
            expected = {
                "manifest": evidence.manifest_hash,
                "scope": artifact.content_hash,
                "facts": evidence.facts_hash(),
                "generation_rule": stage.generation_rule_hash,
            }
            if (
                receipt is None
                or receipt.checker_version != version
                or any(
                    receipt.dependency_hashes.get(key) != value for key, value in expected.items()
                )
            ):
                raise ApprovalError("required validation is missing, stale or for another scope")
        context = self.execution_context(scope.project_id)
        if (
            context.adapter.profile.config_hash != stage.bindings["profile_hash"]
            or context.adapter.profile.remote_root != scope.remote_root
        ):
            raise ApprovalError("actual execution profile or remote root changed")
        for task_id, digest in evidence.input_hashes.items():
            execution_task = context.ledger.get_task(task_id)
            attempts = context.ledger.attempts_for_task(task_id)
            if len(attempts) != 1 or attempts[0].retry_index != 0:
                raise ApprovalError("scope does not authorize retries or ambiguous attempts")
            attempt = attempts[0]
            binding = context.adapter.prepared(attempt.attempt_id).binding
            expected_path = str(PurePosixPath(scope.remote_root) / execution_task.work_path)
            if (
                execution_task.input_hash != digest
                or execution_task.execution_profile_hash != stage.bindings["profile_hash"]
                or binding.task_hash != execution_task_hash(execution_task)
                or binding.resources_hash != stage.bindings["resource_hash"]
                or binding.input_hash != digest
                or binding.profile_hash != stage.bindings["profile_hash"]
                or expected_path != evidence.work_directories[task_id]
            ):
                raise ApprovalError("actual prepared task differs from declared scope facts")
            if (
                attempt.reserved_budget.cpu_hours > stage.cost_per_task.cpu_hours
                or attempt.reserved_budget.gpu_hours > stage.cost_per_task.gpu_hours
            ):
                raise ApprovalError("actual prepared resource reservation exceeds scope estimate")
        return stage

    def _usages(self, project_id: str, scope_hash: str) -> list[ResearchArtifact]:
        return [
            item
            for item in self._all(project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_USAGE)
            if item.content["scope_hash"] == scope_hash
        ]

    def check_trial(self, project_id, artifact, scope, adapter, *, reserve=0):
        trial = getattr(scope, "trial_window", None)
        if not trial:
            return
        decisions = self._all(project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_DECISION)
        record = decisions[-1].content
        if (
            record.get("scope_hash") != artifact.content_hash
            or record.get("status") != "approved"
            or record.get("trial_policy_hash") != content_hash(trial.model_dump(mode="json"))
        ):
            raise ApprovalError("trial scope no longer active")
        first = next(d.content for d in decisions if d.content.get("trial_id") == trial.trial_id)
        start = _positive_integer(first["activated_epoch"])
        deadline = start + trial.duration_seconds
        if record.get("activated_epoch") != start or record.get("deadline_epoch") != deadline:
            raise ApprovalError("trial clock mismatch")
        hashes = {
            d.content["scope_hash"]
            for d in decisions
            if d.content.get("trial_id") == trial.trial_id
        }
        used = sum(
            _positive_integer(u.content["task_count"])
            for u in self._all(project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_USAGE)
            if u.content["scope_hash"] in hashes
        )
        # Explicitly approved child batches have independent exact decisions.
        # Charge them once, including later revocations, to the parent's trial.
        parents = {
            u.content["manifest_hash"]
            for u in self._all(project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_USAGE)
            if u.content["scope_hash"] in hashes
        }
        charged = set(parents)
        for row in self._all(project_id, ResearchArtifactType.BATCH_DECISION):
            decision = row.content
            if decision["state"] != "approved" or decision["manifest_hash"] in charged:
                continue
            child = self.artifacts.read(
                project_id, ResearchArtifactType.SUBMISSION, decision["manifest_version"]
            )
            if child is None or child.content_hash != decision["manifest_hash"]:
                raise ApprovalError("additional trial manifest missing or changed")
            if child.content.get("additional_batch", {}).get("parent_manifest_hash") in parents:
                used += _positive_integer(len(child.content["tasks"]))
                charged.add(child.content_hash)
        if getattr(trial, "rolling", None):
            from .rolling_trial import history, quota, verify_binding, verify_chain

            verify_chain(decisions, trial)

            verify_binding(self, project_id, trial.rolling)

            _, reservations = history(self, project_id, trial)
            used += sum(u["task_count"] for u in reservations if u.get("fill"))
            if charged != parents:
                raise ApprovalError("rolling trial prohibits additional child batches")
            quota(self, project_id, trial, reservations)
        if used + reserve > trial.task_limit:
            raise ApprovalError("cumulative trial task limit exceeded")
        try:
            now = execution_epoch(adapter)
        except Exception as exc:
            raise ApprovalError("trial clock unavailable") from exc
        if not start <= now < deadline:
            raise ApprovalError("trial inactive or expired; reconcile only")

    def trial_submission_check(self, project_id, approval, manifest, context):
        parent_hash = manifest.content.get("additional_batch", {}).get("parent_manifest_hash")
        prefix = "research-authorization:"
        if approval.actor.startswith(prefix):
            digest = approval.actor[len(prefix) :]
        else:
            # Re-approving an already reserved manifest must not erase its deadline.
            reserved = {
                row.content["scope_hash"]
                for row in self._all(project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_USAGE)
                if ((row.content["manifest_hash"] == manifest.content_hash
                 and row.content["manifest_version"] == manifest.version)
                or (parent_hash is not None and row.content["manifest_hash"] == parent_hash))
            }
            timed = {
                row.content["scope_hash"]
                for row in self._all(
                    project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_DECISION
                )
                if row.content.get("trial_id")
            }
            matches = timed & reserved
            if not matches:
                return None
            if len(matches) != 1:
                raise ApprovalError("ambiguous trial reservation")
            digest = matches.pop()
        bound = next(
            (
                a
                for a in self._all(project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION)
                if a.content_hash == digest
            ),
            None,
        )
        if bound is None:
            raise ApprovalError("derived scope not found")
        if not bound.content.get("trial_window"):
            return None
        scope = ResearchAuthorization.model_validate(bound.content)
        trial = scope.trial_window
        assert trial is not None

        def check():
            self._lineage(scope)
            if not any(
                (row.content["manifest_hash"] == manifest.content_hash
                 and row.content["manifest_version"] == manifest.version)
                or (parent_hash is not None and row.content["manifest_hash"] == parent_hash)
                for row in self._usages(project_id, digest)
            ):
                raise ApprovalError("trial submission lacks a matching reservation")
            if parent_hash is not None:
                from .additional_batches import decisions

                decision = decisions(self.workflow, project_id).get(manifest.content_hash)
                if trial.rolling:
                    if trial.rolling.autonomy:
                        from .autonomous import guard
                    else:
                        from .gk_fill import guard
                    guard(self,project_id,digest,manifest,context)
                if (
                    getattr(approval, "artifact_hash", None) != parent_hash
                    or not decision
                    or decision["state"] != "approved"
                    or decision["manifest_version"] != manifest.version
                    or (not getattr(trial.rolling,"autonomy",None) and manifest.content["additional_batch"]["project_max_unfinished"] > trial.slot_limit)
                    or manifest.content["execution_strategy"]["mode"] != "sliding_window"
                ):
                    raise ApprovalError("additional trial batch requires exact approval and limits")
            if getattr(trial.rolling,"autonomy",None):
                from .autonomous import check_runtime
                check_runtime(self,project_id,digest,context)
            if context.ledger.occupied_slots(project_id) >= trial.slot_limit:
                return False
            self.check_trial(project_id, bound, scope, context.adapter)
            return True

        check.slot_limit = trial.slot_limit
        check.autonomy = getattr(trial.rolling,"autonomy",None)
        check.parent = digest
        return check

    def authorize_pending(self, project_id: str) -> object | None:
        with self._lock(project_id):
            active = self.active(project_id)
            if active is None:
                return None
            scope_artifact, scope = active
            from llm_materials.design.authorization import (
                DesignAuthorization,
                authorize_design_pending,
            )

            if isinstance(scope, DesignAuthorization):
                return authorize_design_pending(self, active)
            state = self.workflow.status(project_id)
            if state.phase is not WorkflowPhase.SUBMISSION_REVIEW:
                return None
            last = self.workflow.event_store.read(project_id)[-1]
            pending = last.payload.get("pending_approval", last.payload)
            if not isinstance(pending, dict):
                raise ApprovalError("pending submission identity is missing")
            candidates = [
                item
                for item in self._all(project_id, ResearchArtifactType.SUBMISSION_SCOPE)
                if item.content["manifest_hash"] == pending.get("artifact_hash")
                and item.content["manifest_version"] == pending.get("artifact_version")
            ]
            if not candidates:
                raise ApprovalError("preparation adapter has not bound scope validation evidence")
            evidence = SubmissionScopeEvidence.model_validate(candidates[-1].content)
            stage = self._validate(active, evidence)
            usages = self._usages(project_id, scope_artifact.content_hash)
            previous = next(
                (item for item in usages if item.content["stage_id"] == stage.stage_id), None
            )
            if getattr(scope, "trial_window", None):
                self.check_trial(
                    project_id,
                    scope_artifact,
                    scope,
                    self.execution_context(project_id).adapter,
                    reserve=0 if previous else len(evidence.input_hashes),
                )
            if previous is not None and previous.content["manifest_hash"] != evidence.manifest_hash:
                raise ApprovalError(
                    "stage already consumed; retries or replacement batches need approval"
                )
            if previous is None:
                context = self.execution_context(project_id)
                # A completed queue is insufficient: all earlier stages need both
                # real successful attempts and their accepted-output receipts.
                completions = self._all(project_id, ResearchArtifactType.STAGE_COMPLETION)
                for usage in usages:
                    for task_id in _hash_mapping(usage.content["input_hashes"]):
                        attempts = context.ledger.attempts_for_task(task_id)
                        if not attempts or any(
                            item.normalized_state is not NormalizedExecutionState.FINISHED
                            for item in attempts
                        ):
                            raise ApprovalError(
                                "earlier stage is failed, pending or unknown; "
                                "automatic progression stopped"
                            )
                    completed = next(
                        (
                            item
                            for item in completions
                            if item.content["manifest_hash"] == usage.content["manifest_hash"]
                        ),
                        None,
                    )
                    if completed is None:
                        raise ApprovalError(
                            "earlier stage has not passed output/scientific acceptance"
                        )
                    prior_rule = next(
                        rule for rule in scope.stages if rule.stage_id == usage.content["stage_id"]
                    )
                    prior_check = self._check(project_id, str(completed.content["check_id"]))
                    if (
                        prior_check.check_name != prior_rule.completion_checker
                        or prior_check.checker_version != prior_rule.completion_checker_version
                        or prior_check.dependency_hashes.get("scope") != scope_artifact.content_hash
                        or prior_check.dependency_hashes.get("manifest")
                        != usage.content["manifest_hash"]
                        or prior_check.dependency_hashes.get("outputs")
                        != content_hash(completed.content["outputs"])
                    ):
                        raise ApprovalError("earlier stage acceptance is stale or conflicting")
                for task_id in evidence.input_hashes:
                    if any(
                        item.normalized_state is not NormalizedExecutionState.UNSUBMITTED
                        for item in context.ledger.attempts_for_task(task_id)
                    ):
                        raise ApprovalError(
                            "new scoped submission must contain unsubmitted tasks only"
                        )
                count = len(evidence.input_hashes)
                if (
                    count + sum(_positive_integer(item.content["task_count"]) for item in usages)
                    > scope.max_tasks
                ):
                    raise ApprovalError("research task budget exceeded")
                cost = {
                    key: float(value) * count
                    for key, value in stage.cost_per_task.model_dump().items()
                }
                for key, maximum in scope.budget.model_dump().items():
                    spent = sum(_cost_mapping(item.content["cost"])[key] for item in usages)
                    if not math.isfinite(cost[key]) or spent + cost[key] > maximum:
                        raise ApprovalError(f"research resource budget exceeded: {key}")
                trial = getattr(scope, "trial_window", None)
                if getattr(trial, "rolling", None):
                    from .rolling_trial import history, quota

                    _, reservations = history(self, project_id, trial)
                    quota(self, project_id, trial, reservations, [{
                        "task_count": count, "manifest_hash": evidence.manifest_hash,
                        "recipe": stage.bindings["recipe_hash"], "cost": cost,
                    }])
                # Reserve before granting; a crash can only resume this exact manifest.
                self.artifacts.write_next(
                    project_id,
                    ResearchArtifactType.RESEARCH_AUTHORIZATION_USAGE,
                    {
                        "scope_hash": scope_artifact.content_hash,
                        "stage_id": stage.stage_id,
                        "manifest_version": evidence.manifest_version,
                        "manifest_hash": evidence.manifest_hash,
                        "task_count": count,
                        "cost": {key: value for key, value in cost.items()},
                        "input_hashes": {
                            key: value for key, value in evidence.input_hashes.items()
                        },
                        "evidence_hash": candidates[-1].content_hash,
                    },
                )
            return self.workflow.approve_submission(
                project_id,
                evidence.manifest_version,
                evidence.manifest_hash,
                f"research-authorization:{scope_artifact.content_hash}",
            )

    def completion_usages(self, project_id, scope_hash):
        from .gk_fill import usages
        from .autonomous import reservations
        return ([row.content for row in self._usages(project_id,scope_hash)] +
                usages(self,project_id,scope_hash) + reservations(self,project_id,{scope_hash}))

    def record_completion(
        self, project_id: str, manifest_hash: str, outputs: dict[str, str], check_id: str
    ) -> ResearchArtifact:
        with self._lock(project_id):
            outputs = TypeAdapter(NonEmptyHashes).validate_python(outputs)
            active = self.active(project_id)
            if active is None:
                raise ApprovalError("no active research authorization")
            artifact, scope = active
            usage = next(
                (
                    item
                    for item in self.completion_usages(project_id, artifact.content_hash)
                    if item["manifest_hash"] == manifest_hash
                ),
                None,
            )
            context = self.execution_context(project_id)
            ids=set(usage["input_hashes"]) if usage else set()
            if usage and getattr(getattr(getattr(scope,"trial_window",None),"rolling",None),"autonomy",None):
                from .autonomous import effective_tasks
                ids=effective_tasks(self,project_id,artifact.content_hash,usage,context)
            if (usage is None or not outputs
                or (ids != set(usage["input_hashes"]) and not set(outputs)<=ids)
                or (usage.get("fill") and set(outputs)!=ids)) :
                raise ApprovalError("completion must refer to an authorized stage and real outputs")
            stage = next(
                item for item in scope.stages if item.stage_id == usage["stage_id"]
            )
            receipt = self._check(project_id, check_id)
            if (
                receipt.check_name != stage.completion_checker
                or receipt.checker_version != stage.completion_checker_version
                or receipt.dependency_hashes.get("scope") != artifact.content_hash
                or receipt.dependency_hashes.get("manifest") != manifest_hash
                or receipt.dependency_hashes.get("outputs") != content_hash(outputs)
            ):
                raise ApprovalError("completion receipt is not bound to this stage and its outputs")
            for task_id in ids:
                attempts = context.ledger.attempts_for_task(task_id)
                if not attempts or any(
                    item.normalized_state is not NormalizedExecutionState.FINISHED
                    for item in attempts
                ):
                    raise ApprovalError(
                        "stage completion requires successful real execution attempts"
                    )
            data: dict[str, JsonValue] = {
                "manifest_hash": manifest_hash,
                "outputs": {key: value for key, value in outputs.items()},
                "check_id": check_id,
            }
            for prior in self._all(project_id, ResearchArtifactType.STAGE_COMPLETION):
                if prior.content["manifest_hash"] == manifest_hash:
                    if prior.content != data:
                        raise ApprovalError("accepted stage outputs cannot be overwritten")
                    return prior
            return self.artifacts.write_next(
                project_id, ResearchArtifactType.STAGE_COMPLETION, data
            )
