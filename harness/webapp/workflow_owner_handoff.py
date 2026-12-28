"""Adopt one explicitly chosen main-chat delivery on its bound assignment."""
import argparse
from datetime import datetime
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
    # Keep the entire native message in the receipt. No open-ended suffix
    # matching: conditions, negations and other approval requests fail closed.
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    if (re.fullmatch(r"确认更新分支报告 [0-9a-f]{64}", phrase)
            and len(lines) > 1 and lines[0] in (phrase, f"**{phrase}**")
            and all(re.fullmatch(
                r"(?:请|请你|然后)?(?:反馈问题|反馈给开发对话|将问题反馈给开发对话|开始验证|开始本地验证)[。！!]?",
                line) for line in lines[1:])):
        return "co_research"
    if phrase != "确认意图":
        return None
    if re.fullmatch(
        r"(?:确认意图|\*\*确认意图\*\*)[，,\n]\s*(?:接下来|下面)?(?:我们|请)?(?:设计|规划|讨论)"
        r"(?:在服务器上)?(?:完成)?(?:这次的|本次)?(?:批量)?计算(?:方案|计划)?[。]?", body
    ):
        return "co_research"
    # Normalize only complete pairs in the parser, never in the native receipt.
    if re.fullmatch(r"\*\*[^*]+\*\*", body):
        body = body[2:-2].strip()
    clauses = []
    for part in re.split(r"[，,。！!；;\n]+", body):
        part = part.strip()
        if not part:
            continue
        if "*" in part:
            if not re.fullmatch(r"\*\*[^*]+\*\*", part):
                return None
            part = part[2:-2].strip()
        clauses.append(part)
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


def _linked_intent(root, thread, lead, prompt_id, body, observed_at, context):
    """Link a registered commentary to the immediately following same-turn final prompt."""
    public, discussion = context
    fields = ("project_id", "ownership_version", "task_ref", "binding_revision",
              "round_id", "evidence_hash")
    if (not all(public.get(k) is not None and public[k] == discussion.get(k) for k in fields)
            or public.get("stage") != "lead" or lead.get("child") != thread
            or public.get("artifact", {}).get("sha256") != sha256(lead["body"].encode()).hexdigest()
            or lead != owner_message(root, thread, lead["turn"], lead["message_id"])):
        raise ValueError("WORKFLOW_INTENT_LINK_MISMATCH")
    final = owner_message(root, thread, lead["turn"], prompt_id)
    text = final["body"]
    rid = discussion["round_id"]
    if (final["model"] != lead["model"]
            or [s for s in lead["body"].splitlines() if s.startswith("WORKFLOW_ROUND=")]
            != ["WORKFLOW_ROUND=" + rid]
            or set(re.findall(r"(?<![a-zA-Z0-9-])round-[0-9]+(?![a-zA-Z0-9-])", text)) != {rid}
            or any(t != discussion["task_ref"] for t in re.findall(r"workflow-task-[\w-]+", text))
            or text.strip().splitlines()[-1].strip() != body.strip()
            or not (datetime.fromisoformat(discussion["opened_at"])
                    <= datetime.fromisoformat(lead["observed_at"])
                    < datetime.fromisoformat(final["observed_at"])
                    < datetime.fromisoformat(observed_at))):
        raise ValueError("WORKFLOW_INTENT_LINK_MISMATCH")
    return dict(prompt_sha256=sha256(text.encode()).hexdigest(),
                prompt_call_id=final["native_call_id"], prompt_turn=final["turn"],
                prompt_observed_at=final["observed_at"], lead_dispatch_id=public["dispatch_id"])


def automatic_plan_authorization(root, thread, turn, message_id, revision, data, *, discussion=None):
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
    native = human_confirmation(root, thread, turn, message_id, lead["native"], phrase="确认意图",
                                intent_context=(lead["public"], discussion) if discussion else None)
    if native["mode"] != "automatic" or native != intent["native"]:
        raise ValueError("WORKFLOW_AUTOMATIC_INTENT_REQUIRED")
    return native, intent["public"]["artifact"]


def human_confirmation(root, thread, turn, message_id, synthesis, *, phrase="批准本地验算", expected_prompt=None, intent_context=None):
    """Verify a direct user reply to the selected approval prompt."""
    prompt = None
    seen_lead = linked = False
    allow_link = phrase == "确认意图" and expected_prompt is None and intent_context is not None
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
            if allow_link and msg.get("role") == "assistant":
                linked = (seen_lead and msg.get("phase") == "final_answer"
                          and msg.get("status") == "completed"
                          and metadata.get("turn_id") == synthesis["turn"]
                          and msg.get("id") != synthesis["message_id"])
                seen_lead = (msg.get("phase") == "commentary" and msg.get("status") == "completed"
                             and msg.get("id") == synthesis["message_id"]
                             and metadata.get("turn_id") == synthesis["turn"])
                prompt = None
            if msg.get("role") == "assistant" and msg.get("phase") == "final_answer":
                text = "".join(p.get("text", "") for p in msg["content"])
                prompt = msg.get("id") if (metadata.get("turn_id") == synthesis["turn"]
                                             and phrase in text
                                             and (expected_prompt is None or (
                                                 msg.get("status") == "completed"
                                                 and text.strip().replace("\r\n", "\n") == expected_prompt
                                             ))
                                             and (linked or phrase == "批准本地验算"
                                                  or msg.get("id") == synthesis["message_id"])) else None
            if msg.get("role") == "user":
                seen_lead = False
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
                proof = {}
                if linked:
                    if turn == synthesis["turn"]:
                        break
                    proof = _linked_intent(root, thread, synthesis, prompt, body,
                                           event["timestamp"], intent_context)
                return dict(child=thread, turn=turn, message_id=message_id, prompt_id=prompt, **proof,
                            synthesis_id=synthesis["message_id"], observed_at=event["timestamp"], body=body,
                            **({"mode": mode} if phrase == "确认意图" else {}))
    raise ValueError(
        "WORKFLOW_USER_APPROVAL_UNVERIFIED: 请在当前对话段重新展示确认短语并单独直接回复，"
        "补充要求请另发；无法核验跨段消息的直接回复关系"
    )


def register_owner(registry, pin, thread, task_ref, stage, turn, message_id, *, from_intent=False, round_id=None):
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
    from . import workflow_round as wr
    record=wr.select(pin,record,round_id,binding["revision"],True)
    path = ledger(pin, record)
    with FileLock(str(path) + ".lock"):
        data = _ledger_items(pin, record)
        discussion=record.get("discussion",{})
        if discussion.get("trial") and stage in {"intent-confirmation","confirmation"}:
            target="lead" if stage=="intent-confirmation" else "synthesis"
            previous=next((x for x in data if x["public"]["stage"]==target),None)
            if not previous or from_intent:
                raise ValueError("WORKFLOW_TRIAL_TARGET_REQUIRED")
            native=owner_message(_native_root(),thread,turn,message_id)
            trial=discussion["trial"]
            marker=" ".join(["TRIAL_DECISION",discussion["round_id"],stage,trial["scope_hash"],
                             previous["public"]["artifact"]["sha256"]])
            if marker not in native["body"].splitlines():
                raise ValueError("WORKFLOW_TRIAL_DECISION_REQUIRED")
            sources=[target]
            public=_event(stage,native,sources)
            public.update(mode="delegated",receipt_ref=message_id,status="accepted",
                          approved_artifact=previous["public"]["artifact"],binding_revision=binding["revision"],
                          authorization_artifact=trial,summary="限时授权内代理决策，仅限研究讨论和准备")
        elif stage in {"intent-confirmation", "confirmation"}:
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
            link_scope = None
            if discussion and (target == "lead" or from_intent):
                from .workflow_assignment import active_assignment
                if (active_assignment(pin, thread) or {}).get("task_ref") == task_ref:
                    link_scope = discussion
            if from_intent:
                native, origin = automatic_plan_authorization(
                    _native_root(), thread, turn, message_id, binding["revision"], data, discussion=link_scope,
                )
                sources.append("intent-confirmation")
            else:
                native = human_confirmation(
                    _native_root(), thread, turn, message_id, previous["native"], phrase=phrase,
                    intent_context=(previous["public"], link_scope) if link_scope else None,
                )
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
            sources = [] if stage == "lead" else list(wr.peers(discussion))
            public = _event(stage, native, sources)
        else:
            raise ValueError("WORKFLOW_OWNER_STAGE_NOT_BOUND")
        wr.stamp(record,public,native,read_handoffs(pin,record) if "discussion" in record else [])
        item = dict(task_ref=task_ref, native=native, public=public)
        if item in data:
            return public
        source_rows = {r["stage"]: r for r in read_handoffs(pin, record) if r.get("artifact")}
        if not set(sources) <= source_rows.keys():
            raise ValueError("WORKFLOW_HANDOFF_SOURCE_UNKNOWN")
        if discussion and stage=="synthesis" and any(
            row["public"]["stage"] in sources and row["native"].get("status")=="running" for row in data
        ):
            raise ValueError("WORKFLOW_FINAL_RECEIPT_REQUIRED")
        if stage == "synthesis" and "supplement_of" in source_rows.get("peer-3", {}):
            from .workflow_gemini_supplement import identity
            third = source_rows["peer-3"]
            if (third.get("status") != "accepted"
                    or third["supplemental_parents"] != {k:identity(source_rows[k]) for k in ("peer-1","peer-2")}
                    or len({source_rows[k]["native_call_id"] for k in sources}) != 3):
                raise ValueError("SUPPLEMENT_PARENT_MISMATCH")
            public["supplement_dispatch_id"] = third["dispatch_id"]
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
    parser.add_argument("--round")
    args = parser.parse_args()
    registry = workbench_registry()
    pin = registry.resolve(args.project, args.ownership_version)
    result = register_owner(registry, pin, os.environ["CODEX_THREAD_ID"], args.task_ref,
                            args.stage, args.turn, args.message_id, from_intent=args.from_intent, round_id=args.round)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
