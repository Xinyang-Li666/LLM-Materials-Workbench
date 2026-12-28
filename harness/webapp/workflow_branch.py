"""Owner-side research branch management. No model or scheduler calls."""

import argparse
import json
import os
from pathlib import Path

from harness.services.lead.research_branches import (
    TASK,
    branch_for_task,
    list_branches,
    project_dir,
    register_branch,
    target_for,
)
from harness.services.mcp import scoped_path

from .documents import access
from .local_tls import local_principal, path_owner
from .serve import PROJECT, workbench_registry
from .workflow_assignment import active_assignment
from .workflow_round import rounds


def history(pin, bid):
    project = project_dir(pin)
    directory = scoped_path(project / "routing/assignments", project)
    for path in sorted(directory.glob("workflow-task-*.json")):
        if not TASK.fullmatch(path.stem):
            continue
        target = branch_for_task(project, path.stem)
        if not target or target["branch_id"] != bid:
            continue
        if path_owner(path) != local_principal():
            raise ValueError("WORKFLOW_OWNER_MISMATCH")
        row = json.loads(path.read_bytes())
        if row["ownership_version"] != pin.ownership_version:
            raise ValueError("BRANCH_BINDING_MISMATCH")
        yield row, rounds(pin, row)


def branch_summary(pin, bid, thread=None):
    target = target_for(pin, bid)
    _, allowed = access(pin, pin.project_id == PROJECT)
    rel = target["report_relpath"]
    exists = (Path(pin.state_root).parent / rel).is_file()
    readable = allowed is None or rel in allowed
    result = {
        **target,
        "report_state": "missing" if not exists else "readable" if readable else "unbound",
        "assignments": [],
        "latest_closed": None,
        "open_rounds": [],
    }
    active = active_assignment(pin, thread) if thread else None
    for rec, items in history(pin, bid):
        ref = rec["task_ref"]
        result["assignments"].append(
            dict(
                task_ref=ref,
                objective=rec["objective"],
                current_thread=rec["thread"] == thread,
                active=bool(active and active["task_ref"] == ref),
            )
        )
        for item in items:
            summary = dict(
                task_ref=ref,
                round_id=item["round_id"],
                state=item["state"],
                closed_at=item.get("closed_at"),
                delivery_ref=item.get("delivery_ref"),
            )
            if item["state"] == "closed":
                if not result["latest_closed"] or (summary["closed_at"] or "") > (
                    result["latest_closed"]["closed_at"] or ""
                ):
                    result["latest_closed"] = summary
            elif item["state"] != "legacy":
                result["open_rounds"].append(summary)
    return result


def authorize_read(registry, pin, bid, revision):
    target = target_for(pin, bid)
    snapshot = registry.snapshot()
    if (
        snapshot.revision != revision
        or snapshot.resolve(pin.project_id, pin.ownership_version) != pin
    ):
        raise ValueError("BRANCH_REGISTRY_CHANGED")
    _, allowed = access(pin, pin.project_id == PROJECT)
    rel = target["report_relpath"]
    if allowed is None or rel in allowed:
        return {"revision": revision, "changed": False}
    if not allowed or any("config" in p.as_dict() for p in snapshot.pins):
        raise ValueError("BRANCH_EXPLICIT_DOCUMENT_ROOT_REQUIRED")
    rows = [p.as_dict() for p in snapshot.pins]
    row = next(p for p in rows if p["project_id"] == pin.project_id)
    row["documents"]["paths"].append(rel)
    published = registry.replace(rows, expected_revision=revision)
    return {"revision": published.revision, "changed": True, "document": rel}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("ownership_version", type=int)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list")
    for action in ("register", "status", "authorize-read", "rsi-preview"):
        p = commands.add_parser(action)
        p.add_argument("--id", required=True)
        if action == "register":
            p.add_argument("--name", required=True)
            p.add_argument("--report")
        if action == "authorize-read":
            p.add_argument("--revision", type=int, required=True)
    prepare = commands.add_parser("prepare-integration")
    prepare.add_argument("--source", action="append", required=True, help="branch:task:round")
    prepare.add_argument("--draft", required=True)
    commit = commands.add_parser("commit-integration")
    for key in ("ref", "prompt-turn", "prompt-id", "approval-turn", "approval-id"):
        commit.add_argument("--" + key, required=True)
    args = parser.parse_args()
    registry = workbench_registry()
    pin = registry.resolve(args.project, args.ownership_version)
    if path_owner(project_dir(pin)) != local_principal():
        raise ValueError("WORKFLOW_OWNER_MISMATCH")
    if args.action in ("prepare-integration", "commit-integration"):
        from harness.services.lead.branch_integration import commit_integration, prepare_integration
        from harness.services.lead.research_branches import report_path

        from .workflow_handoff import _native_root
        from .workflow_owner_handoff import human_confirmation, owner_message

        thread = os.environ["CODEX_THREAD_ID"]
        if args.action == "prepare-integration":
            path = report_path(pin.state_root.parent, args.draft)
            sources = [tuple(value.split(":")) for value in args.source]
            if any(len(value) != 3 for value in sources):
                raise ValueError("INTEGRATION_SOURCE")
            result = prepare_integration(pin, sources, path.read_text("utf8"), thread)
        else:

            def authorize(phrase):
                root = _native_root()
                msg = owner_message(root, thread, args.prompt_turn, args.prompt_id)
                proof = human_confirmation(
                    root, thread, args.approval_turn, args.approval_id, msg, phrase=phrase
                )
                if registry.resolve(pin.project_id, pin.ownership_version) != pin:
                    raise ValueError("BRANCH_REGISTRY_CHANGED")
                return proof["message_id"]

            result = commit_integration(pin, args.ref, thread, authorize)
    elif args.action == "list":
        result = dict(revision=pin.revision, branches=list_branches(pin))
    elif args.action == "register":
        result = register_branch(
            pin,
            branch_id=args.id,
            name=args.name,
            report_relpath=args.report or f"reports/branches/{args.id}/研究报告.md",
        )
    elif args.action == "authorize-read":
        result = authorize_read(registry, pin, args.id, args.revision)
    elif args.action == "rsi-preview":
        target_for(pin, args.id)
        items = [item for _, rows in history(pin, args.id) for item in rows]
        from harness.services.lead.branch_evidence import discussion_evidence

        verified = discussion_evidence(pin, args.id)
        result = dict(
            branch_id=args.id,
            source="discussion-rounds",
            closed_with_delivery=len(verified),
            total=len(items),
        )
    else:
        result = branch_summary(pin, args.id, os.environ.get("CODEX_THREAD_ID"))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
