"""Freeze an already prepared project package through the common execution path."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from filelock import FileLock
from pydantic import Field

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract

from llm_materials.contracts.execution import ApprovalStage
from llm_materials.execution.dispatcher import (
    execution_input_hash,
    execution_resources_hash,
    execution_task_hash,
)
from llm_materials.execution.models import ExecutionTask, NormalizedExecutionState, ResourceRequest
from llm_materials.routing.co_research_policy import CliBinding
from llm_materials.execution.strategy import (
    ExecutionStrategyRequest,
    resolve_execution_strategy,
)

from .approval import content_hash
from .artifacts import ResearchArtifactType
from .discussion import ImplementationPlanDraft
from .orchestration import CapabilityUnavailable
from .research_authorization import ResearchAuthorizationService
from .states import WorkflowPhase

PACKAGE_FILENAME = "prepared-execution-package.json"


def reopen_unsubmitted_prepared_plan(workflow, project_id, plan, *, actor, scopes=None):
    """Revise an unsubmitted package without deleting its immutable preparation history.

    This does not approve the replacement plan or authorize a retry. A submission
    intent, including an uncertain one, must be reconciled rather than superseded.
    """
    from .events import EventType, make_event

    state = workflow.status(project_id)
    if state.phase is not WorkflowPhase.SUBMISSION_REVIEW:
        raise ValueError("plan revision requires an unapproved submission review")
    stored = workflow.artifacts.read(project_id, ResearchArtifactType.PLAN, plan.version)
    if stored != plan or plan.project_id != project_id:
        raise ValueError("replacement plan must be persisted in this project")
    scopes = scopes or ResearchAuthorizationService(workflow)
    ledger = scopes.execution_context(project_id).ledger
    version = workflow.artifacts.next_version(project_id, ResearchArtifactType.SUBMISSION) - 1
    manifest = workflow.artifacts.read(project_id, ResearchArtifactType.SUBMISSION, version)
    if manifest is None or not manifest.content.get("attempts"):
        raise ValueError("current prepared attempts are unavailable")
    for item in manifest.content["attempts"]:
        attempt_id = item["attempt_id"]
        try:
            ledger.get_submission_intent(attempt_id)
        except KeyError:
            pass
        else:
            raise ValueError("submission intent exists; reconcile instead of revising")
        attempt = ledger.get_attempt(attempt_id)
        if (
            attempt.scheduler_job_id
            or attempt.normalized_state != NormalizedExecutionState.UNSUBMITTED
        ):
            raise ValueError("only never-submitted attempts may be superseded")
    workflow.event_store.append(
        make_event(
            project_id,
            state.revision + 1,
            EventType.PLAN_DRAFTED,
            actor,
            {
                "artifact_type": "plan",
                "artifact_version": plan.version,
                "artifact_hash": plan.content_hash,
                "superseded_unsubmitted_manifest_hash": manifest.content_hash,
            },
            previous_hash=state.last_event_hash,
        ),
        expected_revision=state.revision,
    )
    return workflow.status(project_id)


def stage_execution_package(
    tasks,
    resources,
    execution_strategy,
    workspace_root: Path,
    files_by_task: Mapping[str, Mapping[str, bytes]],
) -> dict:
    """Stage explicit package bytes before plan approval and return their true hashes.

    UTF-8 shell files are normalized to LF here, before input hashes and plan binding
    are produced. Existing different files are never overwritten.
    """
    root = workspace_root.resolve()
    staged = []
    for raw_task in tasks:
        task = ExecutionTask.model_validate(raw_task)
        files = files_by_task.get(task.task_id, {})
        if set(files) != set(task.forward_files):
            raise ValueError("package bytes must cover exactly the declared forward files")
        work = (root / task.work_path).resolve()
        if not work.is_relative_to(root):
            raise ValueError("task work path escapes execution workspace")
        for name, data in files.items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name:
                raise ValueError("package file path must be relative POSIX")
            content = data
            if relative.suffix.lower() in {".sh", ".bash"}:
                content = (
                    content.decode("utf-8")
                    .replace("\r\n", "\n")
                    .replace("\r", "\n")
                    .encode("utf-8")
                )
            destination = (work / name).resolve()
            if not destination.is_relative_to(work):
                raise ValueError("package file escapes task work path")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and destination.read_bytes() != content:
                raise FileExistsError(f"refusing to overwrite different package input: {name}")
            if not destination.exists():
                destination.write_bytes(content)
        task = task.model_copy(
            update={"input_hash": execution_input_hash(work, task.forward_files)}
        )
        staged.append(task.model_dump(mode="json"))
    return {
        "tasks": staged,
        "resources": ResourceRequest.model_validate(resources).model_dump(mode="json"),
        "execution_strategy": ExecutionStrategyRequest.model_validate(
            execution_strategy
        ).model_dump(mode="json"),
    }


def prepared_package_hash(raw: dict) -> str:
    """Hash the reviewed package specification without its approval back-reference."""
    tasks = []
    for item in raw.get("tasks", []):
        if not isinstance(item, dict):
            raise ValueError("prepared package tasks must be objects")
        tasks.append({key: value for key, value in item.items() if key != "approval_hash"})
    return content_hash(
        {
            "tasks": tasks,
            "resources": raw.get("resources"),
            "execution_strategy": raw.get("execution_strategy"),
            "environment_runtime_profile": raw.get("environment_runtime_profile"),
            "environment_preflight": raw.get("environment_preflight"),
        }
    )


class PreparedPlanReview(StrictContract):
    expected_revision: int = Field(ge=1)
    task_ref: NonEmptyStr = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$")
    ownership_version: int = Field(ge=1)
    binding_revision: int = Field(ge=1)
    package_file: NonEmptyStr
    package_hash: Sha256Hex
    workspace: NonEmptyStr


def _within_project(project: Path, name: str) -> Path:
    path = (project / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(project):
        raise ValueError("prepared plan source escapes the project")
    return path


def prepared_plan_draft(
    project: Path, project_id: str, request: PreparedPlanReview, design_hash: str,
) -> tuple[ImplementationPlanDraft, dict[str, str]]:
    """Review a prepared package locally under the assignment's frozen model binding."""
    project = project.resolve()
    scope = dict(
        project_id=project_id, ownership_version=request.ownership_version, task_ref=request.task_ref
    )
    assignment_name = f"routing/assignments/{request.task_ref}.json"
    assignment = json.loads(_within_project(project, assignment_name).read_text(encoding="utf-8"))
    if any(assignment.get(key) != value for key, value in scope.items()):
        raise ValueError("prepared plan assignment scope mismatch")
    binding_name = f"routing/lead/workflow-{content_hash(scope)}.json"
    bindings = json.loads(_within_project(project, binding_name).read_text(encoding="utf-8"))["bindings"]
    if not bindings:
        raise ValueError("prepared plan requires a current workflow binding")
    binding = bindings[-1]
    if (
        binding["scope"] != scope or binding["revision"] != request.binding_revision
        or binding["workflow_id"] != "research-loop"
    ):
        raise ValueError("prepared plan workflow binding changed")
    switch = {key: binding[key] for key in (
        "request_id", "expected_revision", "workflow_id", "workflow_version", "policy_hash", "models"
    )}
    if content_hash(switch) != binding["command_hash"]:
        raise ValueError("prepared plan workflow binding checksum mismatch")
    models = {}
    policy_hashes = set()
    for seat in ("peer-1", "peer-2"):
        route = binding["routes"][seat]
        cli = CliBinding.model_validate(route["cli"])
        if (
            route["seat"] != seat or route["route_id"] != binding["models"][seat]
            or content_hash(cli.model_dump(mode="json")) != route["route_id"]
        ):
            raise ValueError("prepared plan model binding mismatch")
        models[seat] = cli.model
        policy_hashes.add(route["policy_hash"])
    if len(set(models.values())) != 2 or len(policy_hashes) != 1:
        raise ValueError("prepared plan requires distinct co-research models")

    path = _within_project(project, request.package_file)
    package = json.loads(path.read_text(encoding="utf-8"))
    digest = prepared_package_hash(package)
    if digest != request.package_hash:
        raise ValueError("prepared plan package hash mismatch")
    tasks = tuple(ExecutionTask.model_validate(row) for row in package["tasks"])
    if not tasks or len({row.task_id for row in tasks}) != len(tasks):
        raise ValueError("prepared plan requires unique execution tasks")
    ResourceRequest.model_validate(package["resources"])
    ExecutionStrategyRequest.model_validate(package["execution_strategy"])
    workspace = _within_project(project, request.workspace)
    for task in tasks:
        work_dir = _within_project(workspace, task.work_path)
        if execution_input_hash(work_dir, task.forward_files) != task.input_hash:
            raise ValueError(f"prepared plan input hash mismatch: {task.task_id}")
    return ImplementationPlanDraft(
        steps=tuple(f"Review prepared task {task.task_id}" for task in tasks),
        approval_gates=("plan", "start", "submission"),
        evidence_refs=(
            f"approved-design#sha256={design_hash}",
            f"{binding_name}#revision={request.binding_revision}&sha256={content_hash(binding)}",
            f"{request.package_file}#sha256={digest}",
        ),
        prepared_execution_package_hash=digest,
    ), models


def prepare_execution_package(tasks, resources, context, *, approval_hash: str):
    """Verify staged bytes and prepare DPDispatcher attempts; never submits them."""
    normalized = tuple(ExecutionTask.model_validate(task) for task in tasks)
    if not normalized or len({task.task_id for task in normalized}) != len(normalized):
        raise ValueError("execution package requires nonempty unique tasks")
    resources = ResourceRequest.model_validate(resources)
    prepared, attempts = [], []
    for original in normalized:
        task = original
        profile = context.adapter.profile
        if task.execution_profile_hash != profile.config_hash:
            raise ValueError("prepared task is bound to a different execution profile")
        work_dir = context.adapter.workspace_root / task.work_path
        actual_hash = execution_input_hash(work_dir, task.forward_files)
        if task.input_hash != actual_hash:
            raise ValueError(f"prepared input bytes differ from task hash: {task.task_id}")
        if task.approval_hash != approval_hash:
            raise ValueError(f"task is outside the approved plan: {task.task_id}")
        context.ledger.register_task(task)
        existing = context.ledger.attempts_for_task(task.task_id)
        if len(existing) > 1:
            raise CapabilityUnavailable("PREPARED_PACKAGE_MULTIPLE_ATTEMPTS_REQUIRE_REVIEW")
        if existing:
            attempt = existing[0]
            if attempt.retry_index != 0:
                raise ValueError("prepared package cannot authorize a retry")
            context.adapter.validate_prepared(attempt.attempt_id)
        else:
            # This is an integrity/preparation identity, not evidence of a run-zero.
            prepare_identity = content_hash(
                {
                    "task": execution_task_hash(task),
                    "input": actual_hash,
                    "resources": execution_resources_hash(resources),
                    "profile": profile.config_hash,
                }
            )
            context.adapter.authorize(
                task=task, resources=resources, preflight_hash=prepare_identity
            )
            attempt = context.adapter.prepare(task, resources)
            context.ledger.record_attempt(attempt)
        task_manifest = task.model_dump(mode="json")
        task_manifest["execution_input_hash"] = actual_hash
        prepared.append(task_manifest)
        attempts.append({"task_id": task.task_id, "attempt_id": attempt.attempt_id})
    return {
        "tasks": prepared,
        "attempts": attempts,
        "resources_hash": execution_resources_hash(resources),
        "prepared_count": len(prepared),
        "submitted_count": 0,
    }


def freeze_prepared_execution_package(workflow, artifacts, layout, project_id, *, scopes=None):
    """Route only projects whose approved design explicitly selects this route."""
    directory = layout.project_dir(project_id)
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory / ".prepared-execution-package.lock", timeout=10):
        return _freeze(workflow, artifacts, layout, project_id, scopes=scopes)


def _freeze(workflow, artifacts, layout, project_id, *, scopes, addition=None):
    design_approval = workflow.current_approval(project_id, ApprovalStage.DESIGN)
    if design_approval is None:
        return None
    design = artifacts.read(
        project_id, ResearchArtifactType.DESIGN, design_approval.artifact_version
    )
    if design is None or design.content_hash != design_approval.artifact_hash:
        raise ValueError("approved design artifact is unavailable")
    if design.content.get("execution_route") != "prepared_package":
        return None
    plan_approval = workflow.current_approval(project_id, ApprovalStage.PLAN)
    start_approval = workflow.current_approval(project_id, ApprovalStage.START)
    if plan_approval is None or start_approval is None:
        raise ValueError("prepared package requires approved plan and start")
    plan = artifacts.read(project_id, ResearchArtifactType.PLAN, plan_approval.artifact_version)
    if plan is None or plan.content_hash != plan_approval.artifact_hash:
        raise ValueError("approved plan artifact is unavailable")
    if start_approval.artifact_hash != plan.content_hash:
        raise ValueError("start approval belongs to a different plan")
    state = workflow.status(project_id)
    if addition is not None:
        raw = addition.package
        package_hash = prepared_package_hash(raw)
        if package_hash != addition.package_hash:
            raise ValueError("additional package differs from its declared digest")
        if state.phase is not WorkflowPhase.EXECUTING:
            raise ValueError("additional package requires an executing project")
    else:
        path = layout.project_dir(project_id) / PACKAGE_FILENAME
        if not path.is_file():
            raise CapabilityUnavailable("PREPARED_EXECUTION_PACKAGE_REQUIRED")
        raw = json.loads(path.read_text(encoding="utf-8"))
        package_hash = prepared_package_hash(raw)
        if plan.content.get("prepared_execution_package_hash") != package_hash:
            raise ValueError("prepared package differs from approved plan")
    if addition is None and state.phase not in {
        WorkflowPhase.READY,
        WorkflowPhase.PREPARING,
        WorkflowPhase.SUBMISSION_REVIEW,
        WorkflowPhase.EXECUTION_COMPLETED,
    }:
        raise ValueError("prepared package is not valid in the current workflow phase")
    if addition is None and state.phase is WorkflowPhase.EXECUTION_COMPLETED:
        # An additional batch may be the newest stored version, while the approved
        # primary manifest still owns this package and its completed attempts.
        parent = workflow.current_approval(project_id, ApprovalStage.SUBMISSION)
        if parent is not None:
            original = artifacts.read(
                project_id, ResearchArtifactType.SUBMISSION, parent.artifact_version
            )
            if (
                original is not None
                and original.content_hash == parent.artifact_hash
                and original.content.get("request_hash") == package_hash
            ):
                return {
                    "phase": state.phase.value,
                    "paused": True,
                    "pause_code": "PACKAGE_EXECUTION_COMPLETED",
                }
    scopes = scopes or ResearchAuthorizationService(workflow)
    context = scopes.execution_context(project_id)
    resources = ResourceRequest.model_validate(raw["resources"])
    evidence_owner_project = project_id
    from llm_materials.execution.environment_cache import resolve_md_environment_check
    from llm_materials.validation.capabilities import LammpsRuntimeProfile

    runtime_data = raw.get("environment_runtime_profile")
    if not isinstance(runtime_data, dict):
        from .environment_preflight import find_reusable_md_environment

        observed_candidate, candidate_owner, candidate_decision = find_reusable_md_environment(
            profile=context.adapter.profile, resources=resources, artifacts=artifacts
        )
        if (
            observed_candidate is not None
            and candidate_decision is not None
            and candidate_decision.status == "reusable"
        ):
            runtime_data = observed_candidate.model_dump(mode="json")
            evidence_owner_project = candidate_owner or project_id
        else:
            if (
                candidate_decision is not None
                and "latest_receipt_failed" in candidate_decision.reason_codes
            ):
                return {
                    "phase": state.phase.value,
                    "paused": True,
                    "pause_code": "MD_ENVIRONMENT_CHECK_FAILED",
                    "reason_codes": list(candidate_decision.reason_codes),
                }
            preflight_spec = raw.get("environment_preflight")
            if addition is None and isinstance(preflight_spec, dict):
                return _prepare_environment_probe(
                    workflow,
                    artifacts,
                    project_id,
                    state,
                    context,
                    design,
                    plan,
                    raw,
                    resources,
                    preflight_spec,
                )
            return {
                "phase": state.phase.value,
                "paused": True,
                "pause_code": "MD_ENVIRONMENT_VERIFICATION_REQUIRED",
                "reason_codes": (
                    list(candidate_decision.reason_codes)
                    if candidate_decision is not None
                    else ["runtime_identity_unobserved"]
                ),
            }
    observed = LammpsRuntimeProfile.model_validate(runtime_data)
    receipts = []
    check_ids = raw.get("environment_check_ids", [])
    if not isinstance(check_ids, list):
        raise ValueError("environment_check_ids must be a list")
    for check_id in check_ids:
        if not isinstance(check_id, str) or len(check_id) != 64:
            raise ValueError("invalid environment check identity")
        candidate = artifacts.read_latest_check(project_id, check_id)
        if candidate is not None:
            receipts.append(candidate)
    environment = resolve_md_environment_check(
        context.adapter.profile,
        observed,
        tuple(receipts),
        resources=resources,
        evidence_resolver=lambda ref: _environment_evidence_available(
            evidence_owner_project, ref, artifacts
        ),
    )
    has_local_identity_receipt = any(
        item.dependency_hashes.get("environment_identity") == environment.identity_hash
        for item in receipts
    )
    if environment.identity_hash is not None and not has_local_identity_receipt:
        indexed_source = artifacts.read_environment_check_source(environment.identity_hash)
        if indexed_source is not None:
            evidence_owner_project, indexed = indexed_source
            receipts.append(indexed)
            environment = resolve_md_environment_check(
                context.adapter.profile,
                observed,
                tuple(receipts),
                resources=resources,
                evidence_resolver=lambda ref: _environment_evidence_available(
                    evidence_owner_project, ref, artifacts
                ),
            )
    if environment.status != "reusable":
        return {
            "phase": state.phase.value,
            "paused": True,
            "pause_code": "MD_ENVIRONMENT_VERIFICATION_REQUIRED",
            "reason_codes": list(environment.reason_codes),
        }
    if context.adapter.profile.container_launcher is not None:
        asset_check = context.adapter.check_environment_assets(
            observed, cache_root=layout.root / ".llm-materials" / "environment-assets"
        )
        if asset_check["status"] != "unchanged":
            return {
                "phase": state.phase.value,
                "paused": True,
                "pause_code": "MD_ENVIRONMENT_ASSETS_" + asset_check["status"].upper(),
                "environment_assets": asset_check,
            }
    tasks = tuple(ExecutionTask.model_validate(item) for item in raw["tasks"])
    strategy_request = ExecutionStrategyRequest.model_validate(raw["execution_strategy"])
    strategy = resolve_execution_strategy(context.adapter.profile, strategy_request)
    if any(task.run_id != project_id for task in tasks):
        raise ValueError("prepared task belongs to another project")
    if addition is not None:
        if strategy.mode != "sliding_window" or any(t.dependencies for t in tasks):
            raise ValueError("additional package requires independent ordinary jobs")
        from .additional_batches import validate_addition

        existing = validate_addition(workflow, project_id, addition, tasks, resources, context)
        if existing is not None:
            return existing
    batch = prepare_execution_package(
        tasks, resources, context, approval_hash=package_hash if addition else plan.content_hash
    )
    manifest = {
        "campaign_kind": "prepared_execution_package",
        "stage": "prepared_package",
        "request_hash": package_hash,
        "bindings": {
            "design_hash": design.content_hash,
            "plan_hash": plan.content_hash,
            "profile_hash": context.adapter.profile.config_hash,
            "resources_hash": batch["resources_hash"],
        },
        "tasks": batch["tasks"],
        "attempts": batch["attempts"],
        "execution_strategy": strategy.model_dump(mode="json"),
        "prepared_execution_package": {
            "package_hash": package_hash,
            "prepared_count": batch["prepared_count"],
            "submitted_count": 0,
            "environment_identity_hash": environment.identity_hash,
            "environment_receipt_ref": environment.receipt_ref,
        },
    }
    if addition is not None:
        from .additional_batches import review

        manifest["additional_batch"] = {
            "parent_manifest_hash": addition.parent_manifest_hash,
            "project_max_unfinished": addition.project_max_unfinished,
        }
        artifact = artifacts.write_next(project_id, ResearchArtifactType.SUBMISSION, manifest)
        return review(artifact)
    latest = artifacts.next_version(project_id, ResearchArtifactType.SUBMISSION) - 1
    previous = (
        artifacts.read(project_id, ResearchArtifactType.SUBMISSION, latest) if latest else None
    )
    if previous is not None and previous.content.get("request_hash") == package_hash:
        if state.phase is WorkflowPhase.EXECUTION_COMPLETED:
            return {
                "phase": state.phase.value,
                "paused": True,
                "pause_code": "PACKAGE_EXECUTION_COMPLETED",
            }
        artifact = previous
    else:
        if previous is not None:
            manifest["parent_manifest_hash"] = previous.content_hash
        artifact = artifacts.write_next(project_id, ResearchArtifactType.SUBMISSION, manifest)
    from .diffusion_freeze import _review

    return _review(workflow, project_id, artifact)


def _prepare_environment_probe(
    workflow,
    artifacts,
    project_id,
    state,
    context,
    design,
    plan,
    raw,
    resources,
    preflight_spec,
):
    from llm_materials.validation.preflight import PreflightRequest

    from .environment_preflight import prepare_md_environment_preflight

    request = PreflightRequest.model_validate(preflight_spec["request"])
    if request.runtime_profile is not None:
        raise ValueError(
            "first-use environment preflight cannot contain an observed runtime profile"
        )
    package, batch = prepare_md_environment_preflight(
        context,
        request=request,
        setup_input=str(preflight_spec["setup_input"]),
        potential_mod=str(preflight_spec["potential_mod"]),
        model_path=Path(str(preflight_spec["model_path"])),
        resources=resources,
        approval_hash=plan.content_hash,
    )
    strategy_request = ExecutionStrategyRequest.model_validate(raw["execution_strategy"])
    strategy = resolve_execution_strategy(context.adapter.profile, strategy_request)
    request_hash = content_hash(
        {
            "plan_hash": plan.content_hash,
            "preflight_binding": package.binding.binding_hash,
            "resources": resources.model_dump(mode="json"),
        }
    )
    manifest = {
        "campaign_kind": "md_environment_preflight",
        "stage": "md_environment_preflight",
        "request_hash": request_hash,
        "bindings": {
            "design_hash": design.content_hash,
            "plan_hash": plan.content_hash,
            "profile_hash": context.adapter.profile.config_hash,
            "resources_hash": batch["resources_hash"],
        },
        "tasks": batch["tasks"],
        "attempts": batch["attempts"],
        "execution_strategy": strategy.model_dump(mode="json"),
        "environment_preflight": {
            "package": package.model_dump(mode="json"),
            "resources": resources.model_dump(mode="json"),
            "submitted_count": 0,
        },
    }
    latest_version = artifacts.next_version(project_id, ResearchArtifactType.SUBMISSION) - 1
    latest = (
        artifacts.read(project_id, ResearchArtifactType.SUBMISSION, latest_version)
        if latest_version
        else None
    )
    artifact = (
        latest
        if latest is not None and latest.content.get("request_hash") == request_hash
        else artifacts.write_next(project_id, ResearchArtifactType.SUBMISSION, manifest)
    )
    if state.phase is WorkflowPhase.SUBMISSION_REVIEW:
        return _environment_probe_review_result(artifact, batch)
    from .events import EventType, make_event

    if state.phase is WorkflowPhase.READY:
        workflow.event_store.append(
            make_event(
                project_id,
                state.revision + 1,
                EventType.PREPARATION_STARTED,
                "md-environment-preflight",
                {},
                previous_hash=state.last_event_hash,
            ),
            expected_revision=state.revision,
        )
    state = workflow.status(project_id)
    workflow.event_store.append(
        make_event(
            project_id,
            state.revision + 1,
            EventType.SUBMISSION_PACKAGE_READY,
            "md-environment-preflight",
            {
                "pending_approval": {
                    "artifact_type": ResearchArtifactType.SUBMISSION.value,
                    "artifact_version": artifact.version,
                    "artifact_hash": artifact.content_hash,
                    "proposed_action": "approve bounded MD environment preflight",
                }
            },
            previous_hash=state.last_event_hash,
        ),
        expected_revision=state.revision,
    )
    return _environment_probe_review_result(artifact, batch)


def _environment_probe_review_result(artifact, batch):
    return {
        "phase": WorkflowPhase.SUBMISSION_REVIEW.value,
        "paused": True,
        "pause_code": "APPROVAL_REQUIRED",
        "campaign_kind": "md_environment_preflight",
        "stage": "md_environment_preflight",
        "manifest_version": artifact.version,
        "manifest_hash": artifact.content_hash,
        "task_ids": [item["task_id"] for item in batch["tasks"]],
        "submitted_count": 0,
    }


def _environment_evidence_available(project_id: str, reference: str, artifacts) -> bool:
    from .environment_preflight import project_evidence_available

    return project_evidence_available(
        project_id=project_id, references=(reference,), artifacts=artifacts
    )
