"""Independent submission decisions for additional ordinary batches within one project."""

from typing import Any

from filelock import FileLock
from pydantic import Field

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.contracts.execution import ApprovalStage
from llm_materials.execution.dispatcher import execution_resources_hash

from .approval import ApprovalError
from .artifacts import ResearchArtifactType as Kind
from .states import WorkflowPhase


class AdditionalPackage(StrictContract):
    package: dict[str, Any]
    package_hash: Sha256Hex
    parent_manifest_hash: Sha256Hex
    project_max_unfinished: int = Field(strict=True, ge=1)


class ProjectSlotLimitUpdate(StrictContract):
    expected_version: int = Field(strict=True, ge=0)
    max_unfinished: int = Field(strict=True, ge=1)
    reason: NonEmptyStr


def artifacts(workflow, project, kind, *, start=1):
    store = workflow.artifacts
    for version in range(start, store.next_version(project, kind)):
        item = store.read(project, kind, version)
        if item is None:
            raise ApprovalError(f"missing {kind.value} version {version}")
        yield item


def members(workflow, project, parent):
    return [
        m
        for m in artifacts(workflow, project, Kind.SUBMISSION, start=parent.artifact_version + 1)
        if m.content.get("additional_batch", {}).get("parent_manifest_hash") == parent.artifact_hash
    ]


def recovery_rows(workflow, project, parent, children):
    """Rebuild the review index from each manifest and its own immutable receipts."""
    rows = {
        parent.artifact_hash: {
            "manifest_version": parent.artifact_version,
            "manifest_hash": parent.artifact_hash,
            "approval_state": "approved",
            "collection_receipts": [],
        }
    }
    states = decisions(workflow, project)
    for child in children:
        rows[child.content_hash] = {
            "manifest_version": child.version,
            "manifest_hash": child.content_hash,
            "approval_state": states.get(child.content_hash, {}).get("state", "pending"),
            "collection_receipts": [],
        }
    for receipt in artifacts(workflow, project, Kind.EXECUTION_COLLECTION):
        row = rows.get(receipt.content.get("submission_hash"))
        if row is not None:
            row["collection_receipts"].append(
                {
                    "attempt_id": receipt.content["archive"]["attempt_id"],
                    "version": receipt.version,
                    "content_hash": receipt.content_hash,
                    "diagnostics_only": receipt.content.get("diagnostics_only", False),
                }
            )
    return list(rows.values())


def slot_limit_decision(workflow, project):
    store = workflow.artifacts
    version = store.next_version(project, Kind.PROJECT_SLOT_LIMIT) - 1
    if not version:
        return None
    decision = store.read(project, Kind.PROJECT_SLOT_LIMIT, version)
    if decision is None:
        raise ApprovalError("project slot limit decision is missing")
    return decision


def project_limit(workflow, project):
    """Prefer the current project decision and preserve the legacy batch fallback."""
    decision = slot_limit_decision(workflow, project)
    if decision is not None:
        return decision.content["max_unfinished"]
    store = workflow.artifacts
    version = store.next_version(project, Kind.BATCH_DECISION) - 1
    if not version:
        return None
    decision = store.read(project, Kind.BATCH_DECISION, version)
    if decision is None:
        raise ApprovalError("project batch decision is missing")
    manifest = store.read(project, Kind.SUBMISSION, decision.content["manifest_version"])
    if manifest is None or manifest.content_hash != decision.content["manifest_hash"]:
        raise ApprovalError("project slot limit has no matching frozen manifest")
    return manifest.content["additional_batch"]["project_max_unfinished"]


def update_project_slot_limit(workflow, scopes, project, payload, actor):
    update = ProjectSlotLimitUpdate.model_validate(payload)
    if not actor:
        raise ApprovalError("explicit actor required for project slot limit approval")
    directory = workflow.event_store.layout.project_dir(project)
    with FileLock(directory / ".execution-runtime.lock", timeout=10):
        prior = slot_limit_decision(workflow, project)
        version = prior.version if prior else 0
        requested = update.model_dump(mode="json") | {"actor": actor}
        if prior and all(prior.content.get(key) == value for key, value in requested.items()):
            return {"version": prior.version, **prior.content}
        if update.expected_version != version:
            raise ApprovalError("project slot limit decision version changed")
        state = workflow.status(project)
        if state.phase not in {
            WorkflowPhase.EXECUTION_COMPLETED, WorkflowPhase.DESIGN_REVIEW,
            WorkflowPhase.DESIGN_APPROVED, WorkflowPhase.PLAN_REVIEW, WorkflowPhase.PLAN_APPROVED,
        }:
            raise ApprovalError("project slot limit can only be updated between execution rounds")
        if scopes.execution_context(project).ledger.occupied_slots(project):
            raise ApprovalError("project has in-flight jobs or unresolved submission receipts")
        decision = workflow.artifacts.write_next(project, Kind.PROJECT_SLOT_LIMIT, requested | {
            "previous_max_unfinished": project_limit(workflow, project),
            "workflow_revision": state.revision,
        })
        return {"version": decision.version, **decision.content}


def review(manifest):
    return {
        "phase": "executing",
        "manifest_version": manifest.version,
        "manifest_hash": manifest.content_hash,
        "submitted_count": 0,
        "additional_batch": manifest.content["additional_batch"],
        "attempts": manifest.content["attempts"],
        "tasks": manifest.content["tasks"],
    }


def validate_addition(workflow, project, addition, tasks, resources, context):
    parent = workflow.current_approval(project, ApprovalStage.SUBMISSION)
    if parent is None or parent.artifact_hash != addition.parent_manifest_hash:
        raise ApprovalError("additional batch must reference the active approved manifest")
    original = workflow.artifacts.read(project, Kind.SUBMISSION, parent.artifact_version)
    if (
        original is None
        or original.content_hash != parent.artifact_hash
        or original.content.get("campaign_kind") != "prepared_execution_package"
        or original.content["execution_strategy"]["mode"] != "sliding_window"
        or original.content["bindings"]["resources_hash"] != execution_resources_hash(resources)
        or original.content["bindings"]["profile_hash"] != context.adapter.profile.config_hash
    ):
        raise ApprovalError("original ordinary batch, profile and resource binding required")
    explicit_limit = slot_limit_decision(workflow, project)
    existing_limit = project_limit(workflow, project)
    if existing_limit is not None and existing_limit != addition.project_max_unfinished:
        raise ApprovalError("project slot limit differs from the previous stage")
    root = context.adapter.workspace_root.resolve()
    paths = [(root / t.work_path).resolve() for t in tasks]
    if any(not p.is_relative_to(root) or p == root for p in paths):
        raise ValueError("additional task workspace outside project")

    def overlap(left, right):
        return left.is_relative_to(right) or right.is_relative_to(left)

    if any(overlap(p, q) for i, p in enumerate(paths) for q in paths[i + 1 :]):
        raise ValueError("additional tasks have overlapping work directories")
    by_id = {t.task_id: t for t in tasks}
    for m in artifacts(workflow, project, Kind.SUBMISSION):
        group = m.content.get("additional_batch", {})
        if group.get("parent_manifest_hash") == parent.artifact_hash:
            if explicit_limit is None and group["project_max_unfinished"] != addition.project_max_unfinished:
                raise ApprovalError("project slot limit differs from frozen batch group")
            if m.content["request_hash"] == addition.package_hash:
                return review(m)
        for other in m.content.get("tasks", []):
            if isinstance(other, dict) and other.get("task_id") in by_id:
                raise ApprovalError("additional task already owned by a batch")
    # Local preparation can be interrupted after recording a task but before
    # publishing its manifest. Only the identical retry may reuse its directory.
    for registered in context.ledger.project_tasks(project):
        if by_id.get(registered.task_id) == registered:
            continue
        if any(overlap(p, (root / registered.work_path).resolve()) for p in paths):
            raise ApprovalError("additional work directory already belongs to a prepared task")
    return None


def prepare(workflow, scopes, project, payload):
    from .prepared_package import _freeze

    addition = AdditionalPackage.model_validate(payload)
    directory = workflow.event_store.layout.project_dir(project)
    with (
        FileLock(directory / ".execution-runtime.lock", timeout=10),
        FileLock(directory / ".prepared-execution-package.lock", timeout=10),
    ):
        result = _freeze(
            workflow,
            workflow.artifacts,
            workflow.event_store.layout,
            project,
            scopes=scopes,
            addition=addition,
        )
        if result is None:
            raise ApprovalError("approved prepared-package design required")
        return result


def decisions(workflow, project):
    return {
        d.content["manifest_hash"]: d.content
        for d in artifacts(workflow, project, Kind.BATCH_DECISION)
    }


def decide(workflow, project, *, version, digest, actor, revoke):
    if not actor or type(version) is not int or version < 1:
        raise ApprovalError("explicit actor and manifest version required")
    with FileLock(
        workflow.event_store.layout.project_dir(project) / ".execution-runtime.lock", timeout=10
    ):
        manifest = workflow.artifacts.read(project, Kind.SUBMISSION, version)
        if (
            manifest is None
            or manifest.content_hash != digest
            or "additional_batch" not in manifest.content
        ):
            raise ApprovalError("additional manifest version or hash mismatch")
        parent = workflow.current_approval(project, ApprovalStage.SUBMISSION)
        if (
            parent is None
            or parent.artifact_hash != manifest.content["additional_batch"]["parent_manifest_hash"]
        ):
            raise ApprovalError("additional manifest parent approval changed")
        prior = decisions(workflow, project).get(digest)
        value = {
            "manifest_version": version,
            "manifest_hash": digest,
            "actor": actor,
            "state": "revoked" if revoke else "approved",
        }
        if prior and prior["state"] == value["state"]:
            return prior
        if workflow.status(project).phase is not WorkflowPhase.EXECUTING or (
            prior and prior["state"] == "revoked"
        ):
            raise ApprovalError("batch closed or approval already revoked")
        return workflow.artifacts.write_next(project, Kind.BATCH_DECISION, value).content
