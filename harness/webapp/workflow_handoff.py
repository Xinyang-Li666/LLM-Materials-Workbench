"""Record an owner-selected, completed Codex child turn on its parent assignment."""
import argparse
import json
import os
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from uuid import UUID

from filelock import FileLock
from llm_materials.routing.dispatch import _atomic_json
from llm_materials.storage.layout import StorageLayout
from harness.services.lead.workflow_control import project_model_preferences
from harness.services.lead.workflows import WORKFLOWS
from harness.services.mcp import scoped_path
from .contracts import PRIVATE
from .local_tls import local_principal, path_owner
from .workflow_assignment import assignment


def native_turn(codex_root, parent, child, turn, *, allow_running=False):
    child, turn = str(UUID(child)), str(UUID(turn))
    uri = (codex_root / "state_5.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        row = db.execute("SELECT rollout_path, agent_path FROM threads WHERE id=?", (child,)).fetchone()
    if not row:
        raise ValueError("WORKFLOW_CHILD_UNKNOWN")
    raw = row[0]
    if os.name == "nt" and raw.startswith("\\\\?\\") and raw[5:7] == ":\\":
        raw = raw[4:]
    path = scoped_path(Path(raw), codex_root)
    if path_owner(path) != local_principal() or path.parent == codex_root:
        raise ValueError("WORKFLOW_CHILD_OWNER_MISMATCH")
    context = message = call = completed = started = stopped = None
    with path.open(encoding="utf-8") as stream:
        meta = json.loads(next(stream))
        detail = meta["payload"]
        spawn = detail.get("source", {}).get("subagent", {}).get("thread_spawn", {}) if isinstance(detail.get("source"), dict) else {}
        if (meta["type"] != "session_meta" or detail["id"] != child or detail.get("parent_thread_id") != parent
                or spawn.get("parent_thread_id") != parent or spawn.get("agent_path") != row[1]):
            raise ValueError("WORKFLOW_CHILD_PARENT_MISMATCH")
        for line in stream:
            if not line.endswith("\n") and allow_running:
                break
            event = json.loads(line)
            kind, payload = event["type"], event["payload"]
            if kind == "turn_context" and payload["turn_id"] == turn:
                context = payload
            if kind == "event_msg" and payload.get("turn_id") == turn:
                if payload.get("type") == "task_started":
                    started = event["timestamp"]
                elif payload.get("type") == "turn_aborted":
                    stopped = event["timestamp"]
                    break
            if (kind == "response_item" and payload.get("role") == "assistant" and payload.get("phase") == "final_answer"
                    and payload.get("status") == "completed"
                    and payload.get("internal_chat_message_metadata_passthrough", {}).get("turn_id") == turn):
                message, call = payload, None
            if (kind == "token_usage_record" and message and payload["thread_id"] == child
                    and payload["turn_id"] == turn and payload.get("response_id", "").startswith("resp_")):
                call = payload["response_id"]
            if kind == "event_msg" and payload.get("type") == "task_complete" and payload.get("turn_id") == turn:
                completed = event
                break
    if allow_running and context and started and not completed:
        return dict(child=child, turn=turn, agent_path=row[1], model=context["model"],
                    effort=context["effort"], observed_at=stopped or started,
                    status="stopped" if stopped else "running")
    if not all([context, message, call, completed]):
        raise ValueError("WORKFLOW_CHILD_NATIVE_RECEIPT_INCOMPLETE")
    body = "".join(part["text"] for part in message["content"] if part["type"] == "output_text")
    if not body or completed["payload"]["last_agent_message"] != body:
        raise ValueError("WORKFLOW_CHILD_ARTIFACT_MISMATCH")
    return dict(child=child, turn=turn, agent_path=row[1], message_id=message["id"], native_call_id=call,
                model=context["model"], effort=context["effort"], observed_at=completed["timestamp"], body=body)


def ledger(pin, record):
    project = StorageLayout(pin.state_root).project_dir(pin.project_id)
    return scoped_path(project / "routing" / "assignments" / (record["task_ref"] + ".handoffs.json"), project)


def _ledger_items(pin, record):
    path = ledger(pin, record)
    if not path.exists():
        return []
    if path_owner(path) != record["owner"]:
        raise ValueError("WORKFLOW_HANDOFF_OWNER_MISMATCH")
    events = json.loads(path.read_text("utf-8"))
    for item in events:
        if item["task_ref"] != record["task_ref"]:
            raise ValueError("WORKFLOW_CHILD_ARTIFACT_MISMATCH")
        if ("body" in item["native"]
                and sha256(item["native"]["body"].encode()).hexdigest() != item["public"]["artifact"]["sha256"]):
            raise ValueError("WORKFLOW_CHILD_ARTIFACT_MISMATCH")
    return events


def _native_root():
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex").resolve()


def _event(stage, native, sources):
    event = dict(stage=stage, actual_model=native["model"] if "body" in native else None,
                 requested_model=native["model"], observed_at=native["observed_at"], sources=sources)
    if "body" in native:
        body = native["body"]
        summary = next((line.strip()[:220] for line in body.splitlines()
                        if line.strip() and not PRIVATE.search(line)), native["message_id"])
        return dict(event, native_call_id=native["native_call_id"], summary=summary,
                    artifact=dict(ref="codex-message:" + native["message_id"], sha256=sha256(body.encode()).hexdigest()))
    return dict(event, status=native["status"])


def read_handoffs(pin, record):
    events = []
    rows = _ledger_items(pin, record)
    for item in rows:
        stored = item["native"]
        public = item["public"]
        if stored.get("status") == "running":
            fresh = native_turn(_native_root(), record["thread"], stored["child"], stored["turn"], allow_running=True)
            if (fresh["model"], fresh["effort"]) != (stored["model"], stored["effort"]):
                raise ValueError("WORKFLOW_HANDOFF_MODEL_MISMATCH")
            public = _event(public["stage"], fresh, public["sources"])
        delivery = stored.get("body")
        if "body" not in stored and stored.get("status") == "running":
            delivery = fresh.get("body")
        # A delivery is exposed only on this owner-scoped projection.
        if delivery and (len(delivery) > 24000 or PRIVATE.search(delivery)):
            delivery = None
        events.append(dict(public, owner=stored.get("child") == record["thread"], delivery=delivery))
    from .workflow_claude import projection
    cli = projection(pin, record, rows)
    if cli:
        events.append(cli)
    return events


def register(pin, parent, stage, child, turn, sources, *, track=False, task_ref=None):
    record = assignment(pin, parent, task_ref=task_ref)
    if not record:
        raise ValueError("WORKFLOW_ASSIGNMENT_REQUIRED")
    if stage not in WORKFLOWS["research-loop"].model_seats:
        raise ValueError("WORKFLOW_UNKNOWN_SEAT")
    native = native_turn(_native_root(), parent, child, turn, allow_running=track)
    pref = project_model_preferences(pin).get(stage, {})
    if task_ref:
        from .owner_workflow import build_controller
        from .serve import WorkflowChat, workbench_registry
        from harness.services.lead.workflows import Scope

        scope = Scope(project_id=pin.project_id, ownership_version=pin.ownership_version, task_ref=task_ref)
        controller = build_controller(workbench_registry(), pin, WorkflowChat(pin.project_id, task_ref, parent))
        binding = controller.store.current(scope)
        if binding and binding["workflow_version"] >= 3:
            pref = binding["routes"][stage]["cli"]
            if pref["channel"] != "codex-native":
                raise ValueError("WORKFLOW_HANDOFF_CHANNEL_MISMATCH")
        elif pref.get("channel") == "codex-native":
            raise ValueError("WORKFLOW_BINDING_REQUIRED")
    if (pref.get("channel") not in {"codex", "codex-native"}
            or (pref.get("model"), pref.get("effort")) != (native["model"], native["effort"])):
        raise ValueError("WORKFLOW_HANDOFF_MODEL_MISMATCH")
    public = _event(stage, native, sources)
    item = dict(task_ref=record["task_ref"], native=native, public=public)
    path = ledger(pin, record)
    with FileLock(str(path) + ".lock"):
        data = _ledger_items(pin, record)
        rows = read_handoffs(pin, record)
        if item not in data:
            # Completed legacy handoffs are historical; new owner assignments need user proof.
            if task_ref and binding and binding["workflow_version"] >= 3:
                required = {"intent-confirmation"}
                if stage in {"engineer", "review", "acceptance"}:
                    required.add("confirmation")
                approved = {r["stage"] for r in rows if r.get("status") == "accepted"
                            and r.get("binding_revision") == binding["revision"]}
                if not required <= approved:
                    raise ValueError("WORKFLOW_USER_CONFIRMATION_REQUIRED")
                if not required <= set(sources):
                    raise ValueError("WORKFLOW_APPROVAL_SOURCE_REQUIRED")
            if not set(sources) <= {r["stage"] for r in rows if r.get("artifact")}:
                raise ValueError("WORKFLOW_HANDOFF_SOURCE_UNKNOWN")
            for index, existing in enumerate(data):
                if (existing["native"]["child"], existing["native"]["turn"]) == (child, turn):
                    if (existing["public"]["stage"], existing["public"]["sources"]) != (stage, sources):
                        raise ValueError("WORKFLOW_HANDOFF_CONFLICT")
                    if existing["native"].get("status") != "running":
                        raise ValueError("WORKFLOW_HANDOFF_CONFLICT")
                    data[index] = item
                    break
                if existing["public"]["stage"] == stage:
                    raise ValueError("WORKFLOW_HANDOFF_CONFLICT")
            else:
                data.append(item)
            _atomic_json(path, data)
    return public


def main():
    from .serve import workbench_registry
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("project", "stage", "child", "turn"):
        parser.add_argument(key)
    parser.add_argument("--ownership-version", type=int, required=True)
    parser.add_argument("--source", action="append", default=[])
    parser.add_argument("--track", action="store_true", help="Follow a verified active Codex child turn")
    parser.add_argument("--task-ref")
    args = parser.parse_args()
    pin = workbench_registry().resolve(args.project, args.ownership_version)
    result = register(pin, os.environ["CODEX_THREAD_ID"], args.stage, args.child, args.turn, args.source, track=args.track, task_ref=args.task_ref)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
