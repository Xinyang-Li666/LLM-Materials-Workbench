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
from harness.services.lead.workflow_control import assignment_model_preferences
from harness.services.lead.workflows import WORKFLOWS
from harness.services.mcp import scoped_path
from .contracts import PRIVATE
from .local_tls import local_principal, path_owner
from .workflow_assignment import assignment
from . import workflow_round as wr


def native_turn(codex_root, parent, child, turn, *, allow_running=False, envelopes=None, followup_pair=None):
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
    marker = None
    turns = []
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
            if followup_pair:
                if kind == "event_msg" and payload.get("type") == "task_started":
                    turns.append(payload["turn_id"])
                if kind == "event_msg" and payload.get("type") == "turn_aborted" and (
                        payload.get("turn_id") != followup_pair[0] or payload.get("reason") != "interrupted"):
                    raise ValueError("WORKFLOW_FOLLOWUP_AMBIGUOUS")
                if turns and kind == "response_item" and (payload.get("role") == "user" or
                        (payload.get("phase") == "final_answer" and (message or turns[-1] != followup_pair[1]))):
                    raise ValueError("WORKFLOW_FOLLOWUP_AMBIGUOUS")
                if kind == "event_msg" and payload.get("type") == "task_complete" and turns != list(followup_pair):
                    raise ValueError("WORKFLOW_FOLLOWUP_AMBIGUOUS")
            if kind == "turn_context" and context and payload["turn_id"] != turn:
                break
            if kind == "turn_context" and payload["turn_id"] == turn:
                context = payload
            if kind == "response_item" and context and payload.get("type") == "agent_message":
                if envelopes is not None and any(part.get("text", "").startswith("Message Type: NEW_TASK")
                                                  for part in payload.get("content", [])):
                    envelopes.append(payload)
            if kind == "response_item" and payload.get("role") == "user" and context:
                import re
                content = str(payload.get("content"))
                if "WORKFLOW_DISPATCH=" in content:
                    matches = re.findall(r"WORKFLOW_DISPATCH=([a-f0-9]{64})(?![a-zA-Z0-9])", content)
                    if marker or len(matches) != 1 or content.count("WORKFLOW_DISPATCH=") != 1:
                        raise ValueError("WORKFLOW_ROUND_DISPATCH_MISMATCH")
                    marker = matches[0]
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
    if followup_pair and turns != list(followup_pair):
        raise ValueError("WORKFLOW_FOLLOWUP_AMBIGUOUS")
    if allow_running and context and started and not completed:
        return dict(child=child, turn=turn, agent_path=row[1], **({"input_marker":marker} if marker else {}), model=context["model"],
                    effort=context["effort"], observed_at=stopped or started,
                    status="stopped" if stopped else "running")
    if not all([context, message, call, completed]):
        raise ValueError("WORKFLOW_CHILD_NATIVE_RECEIPT_INCOMPLETE")
    body = "".join(part["text"] for part in message["content"] if part["type"] == "output_text")
    if not body or completed["payload"]["last_agent_message"] != body:
        raise ValueError("WORKFLOW_CHILD_ARTIFACT_MISMATCH")
    return dict(child=child, turn=turn, agent_path=row[1], **({"input_marker":marker} if marker else {}), message_id=message["id"], native_call_id=call,
                model=context["model"], effort=context["effort"], observed_at=completed["timestamp"], body=body)


def ledger(pin, record):
    project = StorageLayout(pin.state_root).project_dir(pin.project_id)
    return scoped_path(project / "routing" / "assignments" / (record["task_ref"] + wr.suffix(record) + ".handoffs.json"), project)


def _ledger_items(pin, record):
    path = ledger(pin, record)
    if not path.exists():
        return []
    if path_owner(path) != record["owner"]:
        raise ValueError("WORKFLOW_HANDOFF_OWNER_MISMATCH")
    events = json.loads(path.read_text("utf-8"))
    for item in events:
        if "discussion" not in record and item["public"].get("round_id") not in (None,wr.FIRST):
            raise ValueError("WORKFLOW_ROUND_RECEIPT_MISMATCH")
        if "discussion" in record and any(item["public"].get(k)!=record["discussion"][k]
                for k in ("round_id","project_id","ownership_version","binding_revision","evidence_hash")):
            raise ValueError("WORKFLOW_ROUND_RECEIPT_MISMATCH")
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
        if "superseded_by" in item:
            continue
        stored = item["native"]
        public = item["public"]
        if stored.get("status") == "running":
            fresh = native_turn(_native_root(), record["thread"], stored["child"], stored["turn"], allow_running=True)
            if (fresh["model"], fresh["effort"]) != (stored["model"], stored["effort"]):
                raise ValueError("WORKFLOW_HANDOFF_MODEL_MISMATCH")
            public = dict(public, **_event(public["stage"], fresh, public["sources"]))
            if "body" in fresh:
                public.pop("status",None)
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
    if "discussion" in record:
        if record["discussion"].get("peer3"):
            from .workflow_gemini import projection as third
            event = third(pin, record)
            if event:
                events.append(event)
        check = projection(pin, dict(record, cli_seat="review"), rows)
        if check:
            events.append(check)
    return events


def _replace_evidence(data, item, retry, pin, record, rounds):
    previous = next((row for row in data if row["public"]["stage"] == "evidence"
                     and "superseded_by" not in row), None)
    if previous is None:
        raise ValueError("WORKFLOW_EVIDENCE_RETRY_TARGET_MISMATCH")
    old = previous["native"]
    new = item["native"]
    if ((old["child"], old["turn"]) != retry or retry == (new["child"], new["turn"])
            or previous["public"]["sources"] != item["public"]["sources"]
            or any((row["native"]["child"], row["native"]["turn"]) ==
                   (new["child"], new["turn"]) for row in data)):
        raise ValueError("WORKFLOW_EVIDENCE_RETRY_TARGET_MISMATCH")
    if old.get("status") not in {"running", "stopped"} or previous["public"].get("artifact"):
        raise ValueError("WORKFLOW_EVIDENCE_ALREADY_ACCEPTED")
    from .workflow_claude import _paths
    cli_state, cli_stream = _paths(pin, record)
    if (rounds or cli_state.exists() or cli_stream.exists()
            or any("evidence" in row["public"]["sources"] for row in data)):
        raise ValueError("WORKFLOW_EVIDENCE_ALREADY_CONSUMED")
    terminal = native_turn(_native_root(), record["thread"], *retry, allow_running=True)
    if terminal.get("status") != "stopped" and "body" not in terminal:
        raise ValueError("WORKFLOW_EVIDENCE_RETRY_NOT_TERMINAL")
    if (terminal["model"], terminal["effort"]) != (old["model"], old["effort"]):
        raise ValueError("WORKFLOW_HANDOFF_MODEL_MISMATCH")
    previous["superseded_by"] = {
        "child": new["child"], "turn": new["turn"],
        "terminal": "stopped" if terminal.get("status") == "stopped" else "completed",
        "observed_at": terminal["observed_at"],
    }
    data.append(item)


def _check_followup_sources(pin, record, info, stage):
    rows = read_handoffs(pin, record)
    for source, artifact in info["upstream"].items():
        if [r.get("artifact") for r in rows if r["stage"] == source] != [artifact]:
            raise ValueError("WORKFLOW_HANDOFF_SOURCE_CHANGED")
    if any(stage in r.get("sources", []) for r in rows):
        raise ValueError("WORKFLOW_HANDOFF_CONFLICT")


def register(pin, parent, stage, child, turn, sources, *, track=False, task_ref=None, retry=None, round_id=None, verify_only=False, followup_of=None):
    record = assignment(pin, parent, task_ref=task_ref)
    if not record:
        raise ValueError("WORKFLOW_ASSIGNMENT_REQUIRED")
    if stage not in WORKFLOWS["research-loop"].model_seats:
        raise ValueError("WORKFLOW_UNKNOWN_SEAT")
    if retry is not None:
        if stage != "evidence" or not task_ref:
            raise ValueError("WORKFLOW_EVIDENCE_RETRY_REQUIRES_BOUND_ASSIGNMENT")
        retry = tuple(str(UUID(value)) for value in retry)
    child, turn = str(UUID(child)), str(UUID(turn))
    envelopes = []
    challenge = None
    previous = None
    if followup_of is not None:
        followup_of = str(UUID(followup_of))
        if not task_ref or not round_id or track or retry or followup_of == turn:
            raise ValueError("WORKFLOW_FOLLOWUP_AMBIGUOUS")
        native = native_turn(_native_root(), parent, child, turn, envelopes=envelopes,
                             followup_pair=(followup_of, turn))
        if "input_marker" in native or "discussion" not in wr.select(pin, record, round_id):
            raise ValueError("WORKFLOW_FOLLOWUP_AMBIGUOUS")
    else:
        native = native_turn(_native_root(), parent, child, turn, allow_running=track, envelopes=envelopes)
    pref = assignment_model_preferences(pin, record["task_ref"]).get(stage, {})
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
    if not round_id and wr.rounds(pin,record):
        raise ValueError("WORKFLOW_ROUND_REQUIRED")
    if round_id and "discussion" in wr.select(pin,record,round_id):
        if not task_ref or not binding or retry:
            raise ValueError("WORKFLOW_ROUND_BINDING_REQUIRED")
        record = wr.select(pin,record,round_id,binding["revision"])
        if record["discussion"]["state"]!="open":
            raise ValueError("WORKFLOW_ROUND_CLOSED")
        info = record["discussion"]["intents"].get(stage)
        if not info or ("input_marker" in native and native["input_marker"] != info["dispatch_id"]):
            raise ValueError("WORKFLOW_ROUND_DISPATCH_MISMATCH")
        if native.get("agent_path", "").startswith("/root/wf_") and native["agent_path"] != (
                "/root/" + wr.task_name(info["dispatch_id"])):
            raise ValueError("WORKFLOW_ROUND_DISPATCH_MISMATCH")
        if "input_marker" not in native:
            from .workflow_native_spawn import verify_spawn
            from .workflow_owner_handoff import _thread_log

            if (info.get("seat") != stage or any(info[k] != record["discussion"][k] for k in
                    ("project_id", "task_ref", "ownership_version", "binding_revision", "round_id", "evidence_hash"))
                    or wr.content_hash({k: v for k, v in info.items() if k != "dispatch_id"}) != info["dispatch_id"]):
                raise ValueError("WORKFLOW_ROUND_DISPATCH_MISMATCH")
            log = _thread_log(_native_root(), parent)
            if followup_of:
                from .workflow_native_spawn import verify_followup
                original = []
                old = native_turn(_native_root(), parent, child, followup_of, allow_running=True, envelopes=original)
                first, _ = verify_spawn(log, parent, old, original, info)
                proof = verify_followup(log, parent, old, native, envelopes, info)
                entries = _ledger_items(pin, record)
                matches = [r for r in entries if r["public"]["stage"] == stage or r["native"].get("child") == child]
                if len(matches) != 1:
                    raise ValueError("WORKFLOW_HANDOFF_CONFLICT")
                previous = matches[0]
                tracked = previous["native"]
                origin = previous["public"]
                if ("superseded_by" in previous or tracked.get("status") != "running"
                        or tracked.get("dispatch_proof") != first or origin["stage"] != stage
                        or origin.get("sources") != sources or origin.get("status") != "running"
                        or any(origin.get(k) != v for k,v in info.items())
                        or any(tracked[k] != old[k] for k in ("child","turn","agent_path","model","effort"))):
                    raise ValueError("WORKFLOW_HANDOFF_CONFLICT")
                _check_followup_sources(pin, record, info, stage)
                native["interrupted_tracking"] = previous
                proof["message_id"] = native["message_id"]
            else:
                proof, challenge = verify_spawn(log, parent, native, envelopes, info)
            if proof["method"] != "native_task_name":
                # A legacy name carries no intent. Never re-adopt a turn used by another round.
                base = {k: v for k, v in record.items() if k != "discussion"}
                for other in wr.rounds(pin, base):
                    if other["round_id"] == round_id:
                        continue
                    for row in _ledger_items(pin, wr.select(pin, base, other["round_id"])):
                        old = row["native"]
                        if (old.get("child"), old.get("turn")) == (child, turn):
                            raise ValueError("WORKFLOW_HANDOFF_CONFLICT")
            native["dispatch_proof"] = proof
            if challenge and not verify_only:
                raise ValueError("WORKFLOW_RECOVERY_CONFIRMATION_REQUIRED: --verify-only")
    public = _event(stage, native, sources)
    wr.stamp(record,public,native,[])
    if verify_only:
        if "discussion" not in record or retry:
            raise ValueError("WORKFLOW_ROUND_REQUIRED")
        return dict(status="confirmation_required" if challenge else "verified", registered=False,
                    project_id=pin.project_id, task_ref=task_ref, round_id=round_id, seat=stage,
                    dispatch_id=info["dispatch_id"], child=child, turn=turn,
                    native_call_id=native.get("native_call_id"), model=native["model"], effort=native["effort"],
                    proof=native.get("dispatch_proof"), confirmation=challenge)
    item = dict(task_ref=record["task_ref"], native=native, public=public)
    path = ledger(pin, record)
    with FileLock(str(path) + ".lock"):
        data = _ledger_items(pin, record)
        if previous:
            if previous not in data or controller.store.current(scope) != binding or wr.select(
                    pin, assignment(pin, parent, task_ref=task_ref), round_id, binding["revision"]
                    )["discussion"] != record["discussion"]:
                raise ValueError("WORKFLOW_HANDOFF_CONFLICT")
            _check_followup_sources(pin, record, info, stage)
        if retry is not None:
            if not binding or binding["workflow_version"] < 3 or controller.store.current(scope) != binding:
                raise ValueError("WORKFLOW_EVIDENCE_RETRY_REQUIRES_BOUND_ASSIGNMENT")
            if item not in data:
                tracked = any(
                    row.get("superseded_by", {}).get("child") == child
                    and row.get("superseded_by", {}).get("turn") == turn
                    and (row["native"]["child"], row["native"]["turn"]) == retry
                    for row in data
                )
                if not tracked:
                    required = {"lead", "intent-confirmation"}
                    approvals = [row["public"] for row in data if row["public"]["stage"] == "intent-confirmation"]
                    if (not required <= set(sources) or not any(
                        approval.get("status") == "accepted" and approval.get("binding_revision") == binding["revision"]
                        for approval in approvals
                    )):
                        raise ValueError("WORKFLOW_USER_CONFIRMATION_REQUIRED")
                    if not set(sources) <= {row["public"]["stage"] for row in data if row["public"].get("artifact")}:
                        raise ValueError("WORKFLOW_HANDOFF_SOURCE_UNKNOWN")
                    _replace_evidence(data, item, retry, pin, record, controller.store.list_rounds(scope))
                    _atomic_json(path, data)
                    return public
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
                if "superseded_by" in existing:
                    if (existing["native"]["child"], existing["native"]["turn"]) == (child, turn):
                        raise ValueError("WORKFLOW_HANDOFF_CONFLICT")
                    continue
                if (existing["native"]["child"], existing["native"]["turn"]) == (child, turn):
                    if (existing["public"]["stage"], existing["public"]["sources"]) != (stage, sources):
                        raise ValueError("WORKFLOW_HANDOFF_CONFLICT")
                    if existing["native"].get("status") != "running":
                        raise ValueError("WORKFLOW_HANDOFF_CONFLICT")
                    data[index] = item
                    break
                if previous and existing == previous:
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
    parser.add_argument("--followup-of", help="Tracked interrupted native turn in this same child")
    parser.add_argument("--track", action="store_true", help="Follow a verified active Codex child turn")
    parser.add_argument("--round")
    parser.add_argument("--verify-only", action="store_true", help="Check native round provenance without registration")
    parser.add_argument("--task-ref")
    parser.add_argument("--retry", nargs=2, metavar=("OLD_CHILD", "OLD_TURN"),
                        help="Replace an unadopted terminal evidence attempt on this assignment")
    args = parser.parse_args()
    pin = workbench_registry().resolve(args.project, args.ownership_version)
    result = register(pin, os.environ["CODEX_THREAD_ID"], args.stage, args.child, args.turn, args.source, track=args.track, task_ref=args.task_ref, retry=args.retry, round_id=args.round, verify_only=args.verify_only, followup_of=args.followup_of)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
