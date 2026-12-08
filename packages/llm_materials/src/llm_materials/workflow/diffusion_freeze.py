"""Freeze diffusion inputs into the existing exact-submission approval gate."""

from __future__ import annotations

import json
import os
from pathlib import Path

from filelock import FileLock

from llm_materials.contracts.execution import ApprovalStage
from llm_materials.execution.dispatcher import (
    execution_resources_hash,
    execution_task_hash,
)
from llm_materials.execution.models import ExecutionAttempt, ExecutionTask
from llm_materials.execution.strategy import resolve_execution_strategy
from llm_materials.recipes.diffusion import DiffusionInputBundle

from .approval import content_hash
from .artifacts import CheckReceipt, ResearchArtifactType
from .diffusion_campaign import (
    DiffusionCampaignBindings,
    DiffusionCampaignCoordinator,
    DiffusionStage,
)
from .diffusion_models import DiffusionExecutionStage, DiffusionPreparationSnapshot
from .events import EventType, make_event
from .orchestration import CapabilityUnavailable
from .ports import StepStatus, WorkflowStepRequest
from .research_authorization import ResearchAuthorizationService
from .states import WorkflowPhase


def diffusion_configuration_hash(snapshot: DiffusionPreparationSnapshot) -> str:
    """Bind scientific configuration without a circular reference to its approval."""
    return content_hash(snapshot.model_dump(mode="json", exclude={"design_hash", "plan_hash"}))


def freeze_prepared_diffusion_stage(workflow, artifacts, layout, project_id, *, scopes=None):
    directory = layout.project_dir(project_id)
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory / ".diffusion-freeze.lock", timeout=10):
        return _freeze(workflow, artifacts, layout, project_id, scopes=scopes)


def _approved_artifact(workflow, artifacts, project_id, stage):
    approval = workflow.current_approval(project_id, stage)
    if approval is None:
        raise ValueError(f"diffusion requires current {stage.value} approval")
    kind = (
        ResearchArtifactType.PLAN
        if stage is ApprovalStage.START
        else ResearchArtifactType(stage.value)
    )
    artifact = artifacts.read(project_id, kind, approval.artifact_version)
    if artifact is None or artifact.content_hash != approval.artifact_hash:
        raise ValueError(f"approved diffusion {stage.value} artifact changed")
    return artifact


def _freeze(workflow, artifacts, layout, project_id, *, scopes):
    design = _approved_artifact(workflow, artifacts, project_id, ApprovalStage.DESIGN)
    if design.content.get("campaign_kind") != "atomic_self_diffusion":
        return None
    plan = _approved_artifact(workflow, artifacts, project_id, ApprovalStage.PLAN)
    start = _approved_artifact(workflow, artifacts, project_id, ApprovalStage.START)
    if start.content_hash != plan.content_hash:
        raise ValueError("start approval belongs to a different plan")
    directory = layout.project_dir(project_id)
    path = directory / "diffusion-preparation.json"
    if not path.is_file():
        raise CapabilityUnavailable("DIFFUSION_PREPARATION_SNAPSHOT_REQUIRED")
    raw = json.loads(path.read_text(encoding="utf-8"))
    request = WorkflowStepRequest.model_validate(raw["request"])
    snapshot = DiffusionPreparationSnapshot.model_validate(request.inputs["snapshot"])
    if request.project_id != project_id or snapshot.project_id != project_id:
        raise ValueError("diffusion preparation belongs to another project")
    if snapshot.design_hash != design.content_hash or snapshot.plan_hash != plan.content_hash:
        raise ValueError("diffusion preparation differs from approved design/plan")
    config_hash = diffusion_configuration_hash(snapshot)
    if plan.content.get("diffusion_configuration_hash") != config_hash:
        raise ValueError("diffusion configuration is outside the approved plan")
    stage = DiffusionExecutionStage(request.inputs["stage"])
    if stage is not DiffusionExecutionStage.PREFLIGHT:
        raise CapabilityUnavailable("DIFFUSION_POST_PREFLIGHT_WIRING_DEFERRED")
    if snapshot.collection_mode != "control_transfer":
        raise CapabilityUnavailable("DIFFUSION_SERVER_ARCHIVE_WIRING_DEFERRED")
    phase = workflow.status(project_id).phase
    if phase not in {
        WorkflowPhase.READY,
        WorkflowPhase.PREPARING,
        WorkflowPhase.SUBMISSION_REVIEW,
        WorkflowPhase.EXECUTION_COMPLETED,
    }:
        raise ValueError("diffusion preparation is not permitted in current phase")
    scopes = scopes or ResearchAuthorizationService(workflow)
    context = scopes.execution_context(project_id)
    if context.adapter.profile.config_hash != snapshot.profile_hash:
        raise ValueError("diffusion execution profile changed")
    strategy = resolve_execution_strategy(context.adapter.profile, snapshot.strategy)
    # Paths and identity are obtained from the configured adapter, never from a caller override.
    inputs = dict(request.inputs)
    inputs.update(
        workspace_root=str(context.adapter.workspace_root),
        profile_id=context.adapter.profile.profile_id,
        profile_hash=context.adapter.profile.config_hash,
        lammps_executable=context.adapter.profile.lammps_executable,
        profile_lammps_executable=context.adapter.profile.lammps_executable,
        approval_hash=plan.content_hash,
        run_id=project_id,
    )
    from .diffusion_counts import summarize_diffusion_workload
    from .diffusion_steps import DiffusionPreparationSteps

    result = DiffusionPreparationSteps().prepare(request.model_copy(update={"inputs": inputs}))
    if result.status is not StepStatus.COMPLETED:
        return {
            "phase": phase.value,
            "paused": True,
            "pause_code": result.error_code,
            "submitted_count": 0,
        }
    tasks = [ExecutionTask.model_validate(item) for item in result.payload["execution_tasks"]]
    if not tasks or len({task.task_id for task in tasks}) != len(tasks):
        raise ValueError("diffusion requires nonempty unique prepared tasks")
    if any(task.run_id != project_id for task in tasks):
        raise ValueError("prepared task belongs to another project")
    workload_counts = summarize_diffusion_workload(snapshot, tuple(tasks)).model_dump(mode="json")
    resources = snapshot.resources_by_stage[stage].resources
    if len(tasks) > snapshot.resources_by_stage[stage].max_tasks:
        raise ValueError("stage exceeds frozen task budget")
    if stage is DiffusionExecutionStage.PREFLIGHT and len(tasks) != 1:
        raise ValueError("exactly one short-test task is permitted")
    if strategy.mode == "scheduler_array" and any(task.dependencies for task in tasks):
        raise ValueError("scheduler array backend does not support these task dependencies")
    preparation_hash = result.payload["preparation_hash"]
    dependencies = {
        "preparation": preparation_hash,
        "profile": snapshot.profile_hash,
        "model": snapshot.model_binding.model_hash,
        "resources": execution_resources_hash(resources),
    }
    checks = _require_checks(
        directory,
        raw.get("check_ids", []),
        dependencies,
        tasks,
        require_node=stage is not DiffusionExecutionStage.PREFLIGHT,
    )
    previous = _latest(artifacts, project_id, ResearchArtifactType.SUBMISSION)
    if previous is not None:
        if previous.content.get("campaign_kind") != "atomic_self_diffusion":
            raise ValueError("diffusion cannot reuse another campaign submission")
        if previous.content.get("configuration_hash") != config_hash:
            raise ValueError("diffusion configuration changed between stages")
        if previous.content.get("preparation_hash") == preparation_hash:
            for reference in previous.content["attempts"]:
                context.adapter.validate_prepared(reference["attempt_id"])
                context.ledger.get_attempt(reference["attempt_id"])
            if phase is WorkflowPhase.EXECUTION_COMPLETED:
                return {
                    "phase": phase.value,
                    "paused": True,
                    "pause_code": "DIFFUSION_NEXT_STAGE_EVIDENCE_REQUIRED",
                }
            return _review(workflow, project_id, previous)
        order = {
            "preflight": "npt_equilibration",
            "npt_equilibration": "fixed_cell_equilibration",
            "fixed_cell_equilibration": "production",
            "production": "analysis",
        }
        if (
            phase is not WorkflowPhase.EXECUTION_COMPLETED
            or order.get(previous.content["stage"]) != stage.value
        ):
            raise ValueError("diffusion stages must complete in frozen order")
    elif stage is not DiffusionExecutionStage.PREFLIGHT:
        raise ValueError("diffusion must begin with the frozen short test")
    campaign_preparations = {}
    if stage in {
        DiffusionExecutionStage.NPT_EQUILIBRATION,
        DiffusionExecutionStage.FIXED_CELL_EQUILIBRATION,
        DiffusionExecutionStage.PRODUCTION,
    }:
        bindings = DiffusionCampaignBindings(
            design_hash=design.content_hash,
            plan_hash=plan.content_hash,
            recipe_hash=content_hash([case.parameters for case in snapshot.cases]),
            model_hash=snapshot.model_binding.model_hash,
            mapping_hash=content_hash(snapshot.model_binding.type_map),
            profile_hash=snapshot.profile_hash,
            resource_hash=content_hash(snapshot.resources_by_stage),
            source_hash=content_hash(snapshot.source_hashes),
        )
        for campaign_id, bundle_data in result.payload["input_bundles"].items():
            coordinator = DiffusionCampaignCoordinator(
                artifacts, project_id=project_id, campaign_id=campaign_id
            )
            state = coordinator._latest_state()
            bundle = DiffusionInputBundle.model_validate(bundle_data)
            parent_hash = None
            if stage is not DiffusionExecutionStage.NPT_EQUILIBRATION and state is not None:
                parent_hash = (
                    state.parent_manifest_hash
                    if state.stage.value == stage.value
                    else state.manifest_hash
                )
            outcome = coordinator.prepare_stage(
                stage=DiffusionStage(stage.value),
                bindings=bindings,
                tasks=bundle.tasks,
                parent_manifest_hash=parent_hash,
            )
            campaign_preparations[campaign_id] = outcome.model_dump(mode="json")
    journal = directory / "diffusion-attempts" / preparation_hash[:16]
    journal.mkdir(parents=True, exist_ok=True)
    attempts = []
    for task in tasks:
        identity = content_hash({"task": execution_task_hash(task), "resources": resources})
        intent = journal / f"{identity[:16]}.intent.json"
        receipt = journal / f"{identity[:16]}.attempt.json"
        context.ledger.register_task(task)
        existing = context.ledger.attempts_for_task(task.task_id)
        if len(existing) > 1:
            raise ValueError("multiple diffusion attempts require manual investigation")
        if receipt.is_file():
            attempt = ExecutionAttempt.model_validate_json(receipt.read_text(encoding="utf-8"))
            if attempt.task_id != task.task_id:
                raise ValueError("prepared attempt receipt belongs to another task")
            context.ledger.record_attempt(attempt)
        elif existing:
            attempt = existing[0]
        else:
            if intent.exists():
                raise CapabilityUnavailable("DIFFUSION_PREPARATION_OUTCOME_UNKNOWN")
            _atomic_json(
                intent,
                {
                    "task_hash": execution_task_hash(task),
                    "input_hash": task.input_hash,
                    "resource_hash": execution_resources_hash(resources),
                },
            )
            context.adapter.authorize(
                task=task, resources=resources, preflight_hash=content_hash(checks)
            )
            attempt = context.adapter.prepare(task, resources)
            _atomic_json(receipt, attempt.model_dump(mode="json"))
            context.ledger.record_attempt(attempt)
        context.adapter.validate_prepared(attempt.attempt_id)
        prepared = context.adapter.prepared(attempt.attempt_id)
        if (
            prepared.binding.task_hash != execution_task_hash(task)
            or prepared.binding.resources_hash != execution_resources_hash(resources)
            or attempt.retry_index != 0
        ):
            raise ValueError("actual prepared attempt does not match frozen task/resources")
        attempts.append(attempt)
    cpu = sum(a.reserved_budget.cpu_hours for a in attempts)
    gpu = sum(a.reserved_budget.gpu_hours for a in attempts)
    ceiling = snapshot.resources_by_stage[stage].cost_summary
    if cpu > ceiling.cpu_hours or gpu > ceiling.gpu_hours:
        raise ValueError("actual site allocation exceeds frozen stage budget")
    manifest = {
        "campaign_kind": "atomic_self_diffusion",
        "stage": stage.value,
        "configuration_hash": config_hash,
        "preparation_hash": preparation_hash,
        "bindings": {
            "design_hash": design.content_hash,
            "plan_hash": plan.content_hash,
            "profile_hash": snapshot.profile_hash,
            "potential_hash": snapshot.model_binding.model_hash,
            "mapping_hash": content_hash(snapshot.model_binding.type_map),
            "model_contract_hash": snapshot.model_evidence.contract_hash,
            "resource_hash": execution_resources_hash(resources),
        },
        "tasks": [task.model_dump(mode="json") for task in tasks],
        "workload_counts": workload_counts,
        "attempts": [{"task_id": a.task_id, "attempt_id": a.attempt_id} for a in attempts],
        "execution_strategy": strategy.model_dump(mode="json"),
        "collection_mode": snapshot.collection_mode,
        "collection_parameters": snapshot.collection_parameters,
        "checks": checks,
        "diffusion_preparation": result.payload,
        "parent_manifest_hash": previous.content_hash if previous else None,
        "campaign_preparations": campaign_preparations,
    }
    artifact = artifacts.write_next(project_id, ResearchArtifactType.SUBMISSION, manifest)
    return _review(workflow, project_id, artifact)


def _require_checks(directory, ids, dependencies, tasks, *, require_node):
    receipts = []
    for check_id in ids:
        if (
            not isinstance(check_id, str)
            or len(check_id) != 64
            or any(c not in "0123456789abcdef" for c in check_id)
        ):
            raise ValueError("invalid diffusion check identity")
        paths = sorted((directory / "artifacts" / "checks" / check_id[:24]).glob("v*.json"))
        if not paths:
            raise CapabilityUnavailable("DIFFUSION_INPUT_CHECKS_REQUIRED")
        receipt = CheckReceipt.model_validate_json(paths[-1].read_text(encoding="utf-8"))
        if (
            content_hash(
                {
                    "check_name": receipt.check_name,
                    "dependency_hashes": receipt.dependency_hashes,
                    "checker_version": receipt.checker_version,
                }
            )
            != check_id
        ):
            raise ValueError("diffusion check identity changed")
        if receipt.check_id != check_id or receipt.status != "passed":
            raise ValueError("diffusion check is missing, changed or failed")
        receipts.append(receipt)
    for task in tasks:
        needed = {**dependencies, "input": task.input_hash}
        if not any(
            r.check_name == "diffusion-static-input"
            and all(r.dependency_hashes.get(k) == v for k, v in needed.items())
            for r in receipts
        ):
            raise CapabilityUnavailable("DIFFUSION_INPUT_CHECKS_REQUIRED")
    if require_node and not any(
        r.check_name == "diffusion-node-preflight"
        and r.dependency_hashes.get("model") == dependencies["model"]
        and r.dependency_hashes.get("profile") == dependencies["profile"]
        for r in receipts
    ):
        raise CapabilityUnavailable("DIFFUSION_NODE_PREFLIGHT_REQUIRED")
    return [r.model_dump(mode="json") for r in receipts]


def _latest(artifacts, project_id, kind):
    version = artifacts.next_version(project_id, kind) - 1
    return artifacts.read(project_id, kind, version) if version else None


def _atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _review(workflow, project_id, artifact):
    campaign_kind = artifact.content.get("campaign_kind", "atomic_self_diffusion")
    proposed_action = (
        "approve exact diffusion stage submission"
        if campaign_kind == "atomic_self_diffusion"
        else "approve exact prepared package submission"
    )
    state = workflow.status(project_id)
    if state.phase in {WorkflowPhase.READY, WorkflowPhase.EXECUTION_COMPLETED}:
        kind = (
            EventType.PREPARATION_STARTED
            if state.phase is WorkflowPhase.READY
            else EventType.NEXT_STAGE_PREPARATION_STARTED
        )
        workflow.event_store.append(
            make_event(
                project_id,
                state.revision + 1,
                kind,
                "diffusion-adapter",
                {},
                previous_hash=state.last_event_hash,
            ),
            expected_revision=state.revision,
        )
        state = workflow.status(project_id)
    if state.phase is WorkflowPhase.PREPARING:
        workflow.event_store.append(
            make_event(
                project_id,
                state.revision + 1,
                EventType.SUBMISSION_PACKAGE_READY,
                "diffusion-adapter",
                {
                    "pending_approval": {
                        "artifact_type": "submission",
                        "artifact_version": artifact.version,
                        "artifact_hash": artifact.content_hash,
                        "proposed_action": proposed_action,
                    }
                },
                previous_hash=state.last_event_hash,
            ),
            expected_revision=state.revision,
        )
    return {
        "phase": WorkflowPhase.SUBMISSION_REVIEW.value,
        "paused": True,
        "pause_code": "APPROVAL_REQUIRED",
        "campaign_kind": campaign_kind,
        "stage": artifact.content["stage"],
        "manifest_version": artifact.version,
        "manifest_hash": artifact.content_hash,
        "task_ids": [t["task_id"] for t in artifact.content["tasks"]],
        "submitted_count": 0,
    }
