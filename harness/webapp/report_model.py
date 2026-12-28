"""Report-only route. Never replace a research-loop binding."""

import json
import re
from hashlib import sha256

from llm_materials.workflow.approval import content_hash
from .workflow_owner_handoff import _thread_log, human_confirmation
from .workflow_handoff import _native_root


def require(ok, message):
    if not ok:
        raise ValueError(message)


def host_proof(ctx, model, effort, reply=None):
    """Read the most recent native tool call. A pending or incomplete list fails closed."""
    path = _thread_log(_native_root(), ctx["thread"])
    call = output = prompt = choice = None
    scopes = {}
    with path.open(encoding="utf8") as f:
        meta = json.loads(next(f))
        require(
            meta["type"] == "session_meta" and meta["payload"]["id"] == ctx["thread"], "wrong host"
        )
        for line in f:
            if not line.endswith("\n"):
                break
            if not any(
                token in line
                for token in ("list_agent_models", "function_call_output", '"user"', "final_answer")
            ):
                continue
            event = json.loads(line)
            if event["type"] != "response_item":
                continue
            v = event["payload"]
            kind = v.get("type")
            md = v.get("internal_chat_message_metadata_passthrough") or {}
            turn = md.get("turn_id")
            if (
                kind == "function_call"
                and v.get("name") == "list_agent_models"
                and v.get("namespace") in (None, "collaboration")
            ):
                call = v.get("call_id") if v.get("status") == "completed" else None
                output = None
            if kind == "function_call_output":
                text = v.get("output", "")
                if call and v.get("call_id") == call:
                    require(output is None, "ambiguous host list")
                    output = text
                if reply and isinstance(text, str) and text.startswith("<codex_delegation>"):
                    scopes.setdefault(turn, set()).update(
                        re.findall(
                            r"(?m)^python -B -X utf8 -m harness\.webapp\.workflow_report check (\S+) (\S+) --ownership-version (\d+) --binding-revision (\d+) ",
                            text,
                        )
                    )
            if not reply:
                continue
            if v.get("role") == "assistant" and v.get("phase") == "final_answer":
                text = "".join(part.get("text", "") for part in v["content"])
                prompt = (turn, v.get("id"), text) if v.get("status") == "completed" else None
            if v.get("role") == "user":
                if v.get("id") == reply[1]:
                    expected = (
                        ctx["project"],
                        ctx["task"],
                        str(ctx["ownership"]),
                        str(ctx["revision"]),
                    )
                    parts = v.get("content", [])
                    require(
                        prompt
                        and prompt[0]
                        and prompt[1]
                        and scopes.get(prompt[0]) == {expected}
                        and prompt[2].startswith(
                            "主报告独立验收入口已通过只读检查，确认绑定 **GPT-6.2 Astra，medium**。"
                        )
                        and (ctx["model"], ctx["effort"]) == ("gpt-6.2-astra", "medium")
                        and (model, effort) == ("gpt-6.3-astra", "medium")
                        and turn == reply[0]
                        and turn != prompt[0]
                        and md.get("content_item_metadata") == [{"provenance": {"type": "user"}}]
                        and len(parts) == 1
                        and parts[0].get("type") == "input_text"
                        and parts[0]["text"].strip() == "确认绑定 **GPT-6.3 Astra，medium** 吧",
                        "unverified direct report correction",
                    )
                    choice = dict(
                        prompt_turn=prompt[0],
                        prompt_id=prompt[1],
                        prompt_sha256=sha256(prompt[2].encode()).hexdigest(),
                        turn=turn,
                        message_id=v["id"],
                        body=parts[0]["text"],
                        observed_at=event["timestamp"],
                    )
                prompt = None
    require(not reply or choice, "missing user correction")
    require(call and isinstance(output, str), "refresh native list_agent_models")
    lines = [s for s in output.splitlines() if s.startswith(f"- {chr(96)}{model}{chr(96)}: ")]
    require(
        len(lines) == 1
        and "Reasoning efforts: " in lines[0]
        and effort
        in [
            s.strip().removesuffix(" (default)")
            for s in lines[0].split("Reasoning efforts: ")[1].rstrip(".").split(",")
        ],
        "report model or effort unavailable; no fallback",
    )
    return dict(call_id=call, sha256=sha256(output.encode()).hexdigest()), choice


def route(ctx, path, args, write):
    existing = json.loads(path.read_bytes()) if path.exists() else None
    if existing:
        require(existing["base"] == ctx, "report route scope changed")
        ctx = dict(
            ctx,
            model=existing["model"],
            effort=existing["effort"],
            report_binding=content_hash(existing),
        )
    if args.action == "model-status":
        return dict(context=ctx, source="report-only" if existing else "workflow")
    if args.action not in ("model-preview", "model-bind"):
        if existing and args.action in ("prepare", "check"):
            host_proof(ctx, ctx["model"], ctx["effort"])
        return ctx
    model, effort = args.model, args.effort
    require(
        model
        and re.fullmatch(r"gpt-[a-z0-9.-]+", model)
        and effort in ("low", "medium", "high", "xhigh"),
        "explicit model and effort required",
    )
    if existing:
        require((model, effort) == (ctx["model"], ctx["effort"]), "already bound")
        return dict(status="already_bound", context=ctx)
    reply = None
    if args.direct_correction:
        require(args.reply_turn and args.reply_id, "original reply required")
        reply = (args.reply_turn, args.reply_id)
    host, approval = host_proof(ctx, model, effort, reply)
    phrase = f"确认独立验收 {model} {effort}"
    prompt = (
        f"仅绑定主报告独立验收，项目 {ctx['project']}，委托 {ctx['task']}，所有权 {ctx['ownership']}，原绑定 {ctx['revision']}。\n"
        f"Codex 原生 {model}，强度 {effort}。不派发、不发布、不改科研角色及授权。请直接回复最后一行。\n{phrase}"
    )
    if args.action == "model-preview":
        return dict(
            base=ctx,
            model=model,
            effort=effort,
            host=host,
            verified_reply=bool(approval),
            prompt=None if approval else prompt,
        )
    if not approval:
        require(
            all([args.reply_turn, args.reply_id, args.prompt_turn, args.prompt_id]),
            "native confirmation required",
        )
        approval = human_confirmation(
            _native_root(),
            ctx["thread"],
            args.reply_turn,
            args.reply_id,
            dict(turn=args.prompt_turn, message_id=args.prompt_id),
            phrase=phrase,
            expected_prompt=prompt,
        )
    data = dict(base=ctx, model=model, effort=effort, host=host, approval=approval)
    write(data)
    return dict(status="bound", report_binding=content_hash(data), model=model, effort=effort)
