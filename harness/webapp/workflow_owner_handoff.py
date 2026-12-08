"""Adopt one explicitly chosen main-chat delivery on its bound assignment."""
import argparse
from hashlib import sha256
import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import UUID

from filelock import FileLock
from llm_materials.routing.dispatch import _atomic_json
from harness.services.lead.workflows import Scope, bound_workflow
from harness.services.mcp import scoped_path
from .local_tls import local_principal, path_owner
from .workflow_assignment import assignment
from .workflow_handoff import _event, _ledger_items, _native_root, ledger, read_handoffs


def _thread_log(root, thread):
    with closing(sqlite3.connect((root / "state_5.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT rollout_path FROM threads WHERE id=?", (thread,)).fetchone()
    if not row:
        raise ValueError("WORKFLOW_MAIN_THREAD_UNKNOWN")
    raw = row[0]
    if os.name == "nt" and raw.startswith("\\\\?\\") and raw[5:7] == ":\\":
        raw = raw[4:]
    path = scoped_path(Path(raw), root)
    if path_owner(path) != local_principal():
        raise ValueError("WORKFLOW_MAIN_THREAD_OWNER_MISMATCH")
    return path


def owner_message(root, thread, turn, message_id):
    thread, turn = str(UUID(thread)), str(UUID(turn))
    path = _thread_log(root, thread)
    context = msg = None
    with path.open(encoding="utf-8") as stream:
        meta = json.loads(next(stream))
        if meta["type"] != "session_meta" or meta["payload"]["id"] != thread:
            raise ValueError("WORKFLOW_MAIN_THREAD_MISMATCH")
        for line in stream:
            if not line.endswith("\n"):
                break
            ev = json.loads(line)
            typ, v = ev["type"], ev["payload"]
            if typ == "turn_context":
                context = v if v.get("turn_id") == turn else None
            if typ == "response_item" and v.get("role") == "assistant":
                if msg is not None:
                    break
                if (context and v.get("id") == message_id and v.get("status") == "completed"
                        and v.get("phase") in {"commentary", "final_answer"}
                        and v.get("internal_chat_message_metadata_passthrough", {}).get("turn_id") == turn):
                    msg = v
            if msg and typ == "token_usage_record":
                if not (context and v.get("thread_id") == thread and v.get("turn_id") == turn
                        and v.get("response_id", "").startswith("resp_")):
                    break
                body = "".join(p["text"] for p in msg["content"] if p["type"] == "output_text")
                if not body.strip():
                    break
                return dict(child=thread, turn=turn, message_id=message_id, native_call_id=v["response_id"],
                            model=context["model"], effort=context.get("effort"),
                            observed_at=ev["timestamp"], body=body)
    raise ValueError("WORKFLOW_MAIN_MESSAGE_UNVERIFIED")



def confirmation_mode(body, phrase):
    """Recognize direct intent and explicitly bounded automation statements."""
    body = body.strip()
    if body in {phrase, f"**{phrase}**"}:
        return "co_research"
    if phrase != "确认意图":
        return None
    clauses = [part.strip().removeprefix("**").removesuffix("**")
               for part in re.split(r"[，,。！!；;\n]+", body) if part.strip()]
    if clauses and clauses[0] in {"我觉得可以", "可以", "好的", "好"}:
        clauses.pop(0)
    if not clauses or clauses.pop(0) != phrase:
        return None
    if not clauses:
        return "co_research"
    if clauses[0] in {"中间不用问我了", "中间不用再确认"}:
        clauses.pop(0)
    if not clauses:
        return None
    command = clauses.pop(0)
    if command in {"自主完成整个流程", "自主完成整个流程吧"}:
        if not clauses or clauses.pop(0) not in {"直到验收结束", "直到验收完成"}:
            return None
    elif command not in {"按自动开发模式执行到验收", "按自动研究模式执行到验收",
                         "自主执行到验收结束", "自动执行到验收结束"}:
        return None
    details = {"公研的方案做的详细一些", "共研的方案做得详细一些",
               "共研方案详细一些", "验收也是", "验收也详细一些"}
    return "automatic" if all(part in details for part in clauses) else None


def automatic_plan_authorization(root, thread, turn, message_id, revision, data):
    """Reuse only an explicit same-revision user intent once a plan exists."""
    intent = next((row for row in data if row["public"]["stage"] == "intent-confirmation"), None)
    lead = next((row for row in data if row["public"]["stage"] == "lead"), None)
    if (not intent or not lead or lead["native"].get("child") != thread
            or intent["public"].get("status") != "accepted"
            or intent["public"].get("mode") != "automatic"
            or intent["public"].get("binding_revision") != revision
            or intent["public"].get("approved_artifact") != lead["public"].get("artifact")
            or (intent["native"].get("turn"), intent["native"].get("message_id")) != (turn, message_id)):
        raise ValueError("WORKFLOW_AUTOMATIC_INTENT_REQUIRED")
    native = human_confirmation(root, thread, turn, message_id, lead["native"], phrase="确认意图")
    if native["mode"] != "automatic" or native != intent["native"]:
        raise ValueError("WORKFLOW_AUTOMATIC_INTENT_REQUIRED")
    return native, intent["public"]["artifact"]


def human_confirmation(root, thread, turn, message_id, synthesis, *, phrase="批准本地验算"):
    """Verify a direct user reply to the selected approval prompt."""
    prompt = None
    with _thread_log(root, thread).open(encoding="utf-8") as stream:
        meta = json.loads(next(stream))
        if meta["type"] != "session_meta" or meta["payload"]["id"] != thread:
            raise ValueError("WORKFLOW_MAIN_THREAD_MISMATCH")
        for line in stream:
            if not line.endswith("\n"):
                break
            event = json.loads(line)
            if event["type"] != "response_item":
                continue
            msg = event["payload"]
            metadata = msg.get("internal_chat_message_metadata_passthrough", {})
            if msg.get("role") == "assistant" and msg.get("phase") == "final_answer":
                text = "".join(p.get("text", "") for p in msg["content"])
                prompt = msg.get("id") if (metadata.get("turn_id") == synthesis["turn"]
                                             and phrase in text
                                             and (phrase == "批准本地验算"
                                                  or msg.get("id") == synthesis["message_id"])) else None
            if msg.get("role") == "user":
                if msg.get("id") != message_id:
                    prompt = None
                    continue
                parts = msg["content"]
                if (not prompt or metadata.get("turn_id") != turn
                        or metadata.get("content_item_metadata") != [{"provenance": {"type": "user"}}]
                        or len(parts) != 1 or parts[0]["type"] != "input_text"):
                    break
                body = parts[0]["text"]
                mode = confirmation_mode(body, phrase)
                if mode is None:
                    break
                return dict(child=thread, turn=turn, message_id=message_id, prompt_id=prompt,
                            synthesis_id=synthesis["message_id"], observed_at=event["timestamp"], body=body,
                            **({"mode": mode} if phrase == "确认意图" else {}))
    raise ValueError("WORKFLOW_USER_APPROVAL_UNVERIFIED")


def register_owner(registry, pin, thread, task_ref, stage, turn, message_id, *, from_intent=False):
    if from_intent and stage != "confirmation":
        raise ValueError("WORKFLOW_AUTOMATIC_PLAN_STAGE_REQUIRED")
    from .owner_workflow import build_controller
    from .serve import WorkflowChat
    chat = WorkflowChat(pin.project_id, task_ref, thread)
    record = assignment(pin, thread, task_ref=task_ref)
    if not record:
        raise ValueError("WORKFLOW_ASSIGNMENT_REQUIRED")
    control = build_controller(registry, pin, chat)
    scope = Scope(project_id=pin.project_id, ownership_version=pin.ownership_version, task_ref=task_ref)
    binding = control.store.current(scope)
    if not binding or not bound_workflow(binding).owner_stages:
        raise ValueError("WORKFLOW_OWNER_STAGE_NOT_BOUND")
    path = ledger(pin, record)
    with FileLock(str(path) + ".lock"):
        data = _ledger_items(pin, record)
        if stage in {"intent-confirmation", "confirmation"}:
            target = "lead" if stage == "intent-confirmation" else "synthesis"
            previous = next((r for r in data if r["public"]["stage"] == target
                             and r["native"].get("child") == thread), None)
            if previous is None:
                raise ValueError("WORKFLOW_HANDOFF_SOURCE_UNKNOWN")
            sources = [target]
            guarded = any(r["public"]["stage"] == "intent-confirmation" for r in data)
            phrase = ("确认意图" if target == "lead" else
                      "确认执行方案" if guarded else "批准本地验算")
            origin = None
            if from_intent:
                native, origin = automatic_plan_authorization(
                    _native_root(), thread, turn, message_id, binding["revision"], data,
                )
                sources.append("intent-confirmation")
            else:
                native = human_confirmation(_native_root(), thread, turn, message_id, previous["native"], phrase=phrase)
            public = dict(stage=stage, receipt_ref=message_id, observed_at=native["observed_at"],
                          sources=sources, summary="用户" + phrase, status="accepted",
                          approved_artifact=previous["public"]["artifact"], binding_revision=binding["revision"],
                          artifact=dict(ref="codex-user-message:" + message_id,
                                        sha256=sha256(native["body"].encode()).hexdigest()))
            if origin:
                public.update(mode="automatic", authorization_artifact=origin, summary="沿用本轮自动执行授权")
            elif stage == "intent-confirmation":
                public["mode"] = native["mode"]
        elif stage in bound_workflow(binding).owner_stages:
            native = owner_message(_native_root(), thread, turn, message_id)
            sources = [] if stage == "lead" else ["peer-1", "peer-2"]
            public = _event(stage, native, sources)
        else:
            raise ValueError("WORKFLOW_OWNER_STAGE_NOT_BOUND")
        item = dict(task_ref=task_ref, native=native, public=public)
        if item in data:
            return public
        source_rows = {r["stage"]: r for r in read_handoffs(pin, record) if r.get("artifact")}
        if not set(sources) <= source_rows.keys():
            raise ValueError("WORKFLOW_HANDOFF_SOURCE_UNKNOWN")
        if stage == "synthesis" and source_rows["peer-2"].get("dispatch_id"):
            public["source_artifacts"] = {key: source_rows[key]["artifact"] for key in sources}
            if item in data:
                return public
        if any(row["public"]["stage"] == stage or (native.get("native_call_id") and row["public"].get("native_call_id") == native["native_call_id"])
               for row in data):
            raise ValueError("WORKFLOW_HANDOFF_CONFLICT")
        _atomic_json(path, [*data, item])
    return public


def main():
    from .serve import workbench_registry
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("project", "task_ref", "stage", "turn", "message_id"):
        parser.add_argument(arg)
    parser.add_argument("--ownership-version", type=int, required=True)
    parser.add_argument("--from-intent", action="store_true", help="Use an explicit same-task automatic intent for the plan gate")
    args = parser.parse_args()
    registry = workbench_registry()
    pin = registry.resolve(args.project, args.ownership_version)
    result = register_owner(registry, pin, os.environ["CODEX_THREAD_ID"], args.task_ref,
                            args.stage, args.turn, args.message_id, from_intent=args.from_intent)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
