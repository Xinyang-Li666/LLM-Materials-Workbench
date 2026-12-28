"""Register an owner-requested workflow assignment for the originating Codex chat."""

import argparse
import json
import os
import re
from pathlib import Path
from uuid import UUID

from filelock import FileLock
from llm_materials.routing.dispatch import _atomic_json
from llm_materials.storage.layout import StorageLayout
from llm_materials.workflow.approval import content_hash

from harness.services.mcp import scoped_path

from .local_tls import local_principal, path_owner


def assignment(pin, thread, *, objective=None, assignment_id=None, task_ref=None, branch_id=None):
    from harness.services.lead.research_branches import remember_target, resolve_target, target_for

    if branch_id is not None and (not assignment_id or objective is None):
        raise ValueError("BRANCH_ASSIGNMENT_ID_REQUIRED")
    target = target_for(pin, branch_id) if branch_id is not None else None
    thread = str(UUID(thread))
    root = Path(pin.state_root)
    project = scoped_path(StorageLayout(root).project_dir(pin.project_id), root)
    principal = local_principal()
    if path_owner(project) != principal:
        raise ValueError("WORKFLOW_OWNER_MISMATCH")
    identity = dict(
        project_id=pin.project_id,
        ownership_version=pin.ownership_version,
        thread=thread,
        owner=principal,
    )

    def reference(fields):
        return "workflow-task-" + content_hash(fields)[:32]

    if assignment_id is not None:
        identity["assignment_id"] = str(UUID(assignment_id))
    if task_ref is None:
        task_ref = reference(identity)
    elif (
        objective is not None
        or assignment_id is not None
        or not re.fullmatch(r"workflow-task-[0-9a-f]{32}", task_ref)
    ):
        raise ValueError("WORKFLOW_ASSIGNMENT_MISMATCH")
    path = scoped_path(project / "routing" / "assignments" / (task_ref + ".json"), project)

    def read():
        if not path.exists():
            return None
        data = json.loads(path.read_text("utf-8"))
        if path_owner(path) != principal or any(data.get(k) != v for k, v in identity.items()):
            raise ValueError("WORKFLOW_ASSIGNMENT_MISMATCH")
        stored_identity = dict(identity)
        if "assignment_id" in data:
            stored_identity["assignment_id"] = str(UUID(data["assignment_id"]))
        if (data.get("task_ref"), reference(stored_identity)) != (task_ref, task_ref):
            raise ValueError("WORKFLOW_ASSIGNMENT_MISMATCH")
        saved_target = resolve_target(pin, data)
        if objective is not None and saved_target != target:
            raise ValueError("BRANCH_BINDING_MISMATCH")
        return data

    if objective is None:
        return read()
    if not objective.strip():
        raise ValueError("WORKFLOW_OBJECTIVE_REQUIRED")
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        data = read()
        if data is None:
            row = dict(**identity, task_ref=task_ref, objective=objective)
            if target:
                remember_target(project, task_ref, target)
            else:
                # Reject dangling branch intentions before persisting a legacy assignment.
                resolve_target(pin, row)
            if target:
                row.update(branch_id=branch_id, branch_target=target)
            _atomic_json(path, row)
        elif data.get("objective") != objective:
            raise ValueError("WORKFLOW_OBJECTIVE_CHANGED")
        return read()


def active_path(pin, thread):
    project = StorageLayout(pin.state_root).project_dir(pin.project_id)
    return scoped_path(project / "routing" / "assignments" / f"active-{UUID(thread)}.json", project)


def active_assignment(pin, thread):
    path = active_path(pin, thread)
    if not path.exists():
        return None
    if path_owner(path) != local_principal():
        raise ValueError("WORKFLOW_OWNER_MISMATCH")
    active = json.loads(path.read_text("utf-8"))
    record = assignment(pin, thread, task_ref=active["task_ref"])
    if record is None:
        raise ValueError("WORKFLOW_ASSIGNMENT_MISMATCH")
    return active


def activate_assignment(pin, thread, task_ref, *, skip_review=False):
    if assignment(pin, thread, task_ref=task_ref) is None:
        raise ValueError("WORKFLOW_ASSIGNMENT_MISMATCH")
    path = active_path(pin, thread)
    with FileLock(str(path) + ".lock"):
        active_assignment(pin, thread)
        _atomic_json(path, {"task_ref": task_ref, "skip_review": skip_review})


def main():
    from .serve import workbench_registry

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("ownership_version", type=int)
    parser.add_argument("objective")
    parser.add_argument("--branch-id")
    parser.add_argument("--assignment-id", help="UUID for an independent task in the same chat")
    parser.add_argument(
        "--activate",
        action="store_true",
        help="Show this new assignment in the current chat workbench",
    )
    parser.add_argument(
        "--skip-review",
        action="store_true",
        help="Skip independent review for this active assignment",
    )
    args = parser.parse_args()
    if args.skip_review and not args.activate:
        parser.error("--skip-review requires --activate")
    pin = workbench_registry().resolve(args.project, args.ownership_version)
    result = assignment(
        pin,
        os.environ["CODEX_THREAD_ID"],
        objective=args.objective,
        assignment_id=args.assignment_id,
        branch_id=args.branch_id,
    )
    if args.activate:
        activate_assignment(pin, result["thread"], result["task_ref"], skip_review=args.skip_review)
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("project_id", "ownership_version", "task_ref", "objective")
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
