"""A single separately approved Gemini supplement after A and B delivered."""
import argparse
from datetime import UTC, datetime
import json
import os
from filelock import FileLock
from llm_materials.routing.dispatch import _atomic_json
from llm_materials.workflow.approval import canonical_json, content_hash
from . import workflow_round as wr, workflow_claude as b, workflow_gemini as c
from .workflow_handoff import _ledger_items, ledger, _native_root
from .workflow_owner_handoff import human_confirmation
from .workflow_reproposal import scope


def paths(pin, rec):
    base = ledger(pin,rec)
    return tuple(wr.scoped_path(base.with_suffix(".supplement-1."+ext+".json"), base.parent)
                 for ext in ("neon-intent","neon-response"))


def identity(event):
    return {k:event[k] for k in ("dispatch_id","artifact","native_call_id","actual_model")}


def derive(plan):
    old = plan["previous"]
    info = dict(old, supplement_of=old["dispatch_id"], supplement_grant=content_hash(plan))
    del info["dispatch_id"]
    return dict(info,dispatch_id=content_hash(info))


def prompt(plan):
    old = plan["previous"]
    deadline = datetime.fromtimestamp(plan["trial"]["deadline_epoch"],UTC).isoformat()
    return (f"仅补充研究 C | {old['project_id']} | {old['task_ref']} | {old['round_id']} | 绑定 {old['binding_revision']}\n"
            f"沿用已交付 A、B，证据 {old['evidence_hash']}。放弃 C 此前所有旧答复，迟到不采纳，旧请求仍可能计费。\n"
            f"仅向 {c.HOST} 外发原共同材料，不含 A、B 提案。{c.MODEL} medium 串行 SSE 一次，接受可能重复计费。"
            "不重试、不回退、不授权计算，不延长原期限。\n"
            f"原截止 {deadline}\n批准补充研究 C {content_hash(plan)[:16]}")


def approve(rec,plan,proof):
    if not all(proof.get(k) for k in ("prompt_turn","prompt_id","approval_turn","approval_id")) or (
            proof["prompt_turn"] == proof["approval_turn"]):
        raise ValueError("SUPPLEMENT_DIRECT_REPLY_REQUIRED")
    text = prompt(plan)
    answer = human_confirmation(_native_root(),rec["thread"],proof["approval_turn"],proof["approval_id"],
        dict(turn=proof["prompt_turn"], message_id=proof["prompt_id"]),
        phrase=text.splitlines()[-1],expected_prompt=text)
    trial = plan["trial"]
    if not (trial["activated_epoch"] <= datetime.fromisoformat(answer["observed_at"]).timestamp()
            <= datetime.now(UTC).timestamp() < trial["deadline_epoch"]):
        raise ValueError("SUPPLEMENT_EXPIRED")
    return answer


def prepare(pin,rec,binding):
    item = rec["discussion"]
    direct = item.get("peer3") == c.SSE and "replacement" not in item
    legacy = item.get("peer3") == c.ROUTE and item.get("replacement")
    if not item.get("trial") or not (direct or legacy) or item["state"] != "open":
        raise ValueError("SUPPLEMENT_ACTIVE_TRIAL_REQUIRED")
    wr.guard(pin,item)
    rows = _ledger_items(pin,rec)
    if direct:
        # Rebuild all three frozen intents without authorizing a B/C replacement.
        scope(rec,binding,rows,item["trial"]["deadline_epoch"],route=c.SSE)
    else:
        previous = item["replacement"]["plan"]
        if scope(rec,binding,rows,previous["deadline"]) != previous:
            raise ValueError("SUPPLEMENT_BINDING_CHANGED")
    a, = [r["public"] for r in rows if r["public"]["stage"]=="peer-1" and not r.get("superseded_by")]
    bp, stream = b._paths(pin,rec)
    _,_,state = b._attempt(bp,stream,rec)
    if not state or state["status"] != "accepted":
        raise ValueError("SUPPLEMENT_B_REQUIRED")
    second = b._event(state,binding,rec,rows)
    if (not second.get("native_call_id") or second["native_call_id"] == a["native_call_id"]
            or a["actual_model"] != binding["routes"]["peer-1"]["cli"]["model"]):
        raise ValueError("SUPPLEMENT_IDENTITY_CHANGED")
    prior = c.original_projection(pin,rec)
    sent,received = c.paths(pin,rec)
    diagnostic = (prior or {}).get("diagnostic", {})
    if (not prior or prior["status"] != "reconciling" or received.exists()
            or (direct and (sent.with_suffix(".failure.json").exists()
                            or diagnostic.get("code") != "NO_TRANSPORT_EVIDENCE"))
            or (legacy and diagnostic.get("phase") != "awaiting_headers")):
        raise ValueError("SUPPLEMENT_PRIOR_UNVERIFIED")
    _, payload = b._inputs(rows,binding["revision"],canonical_json(item["evidence"]),rolling=True)
    old = item["intents"][c.SEAT]
    frozen = json.loads(sent.read_bytes())
    if frozen["digest"] != content_hash([item["peer3"],old,c.request(old,payload)]):
        raise ValueError("SUPPLEMENT_EVIDENCE_CHANGED")
    plan = dict(previous=old, trial=item["trial"], original_mark=content_hash(frozen),
                route=c.SSE, calls=1, parents={"peer-1":identity(a),"peer-2":identity(second)})
    if direct:
        plan["binding_hash"] = content_hash(binding)
    return plan,c.request(derive(plan),payload)


def project(pin,rec,mark,sent,received):
    item = rec["discussion"]
    plan = mark["plan"]
    info = derive(plan)
    if (plan["previous"] != item["intents"][c.SEAT] or plan["trial"] != item["trial"]
            or plan["route"] != c.SSE or plan["calls"] != 1 or mark["route"] != c.SSE
            or mark["info"] != info or mark["native"]["body"].strip().strip("*") != prompt(plan).splitlines()[-1]):
        raise ValueError("SUPPLEMENT_SCOPE_CHANGED")
    if item.get("peer3") == c.SSE:
        original, _ = c.paths(pin,rec)
        if (not plan.get("binding_hash") or c.path_owner(original) != rec["owner"]
                or content_hash(json.loads(original.read_bytes())) != plan["original_mark"]):
            raise ValueError("SUPPLEMENT_ORIGINAL_CHANGED")
    result = c.read_result(rec,info,mark,sent,received)
    return dict(result, supplemental_parents=plan["parents"])


def manage(pin,base,control,rid,revision,proof=None):
    with FileLock(str(wr.index(pin,base))+".lock",timeout=0):
        rec = wr.select(pin,base,rid,revision)
        sent, received = paths(pin,rec)
        if sent.exists() or received.exists():
            return c.projection(pin,rec)
        with FileLock(str(ledger(pin,rec))+".lock",timeout=0):
            if control.store.list_rounds(b._scope(rec)):
                raise ValueError("WORKFLOW_OTHER_RUNNER_ACTIVE")
            binding = b._binding(control,b._scope(rec),revision)
            plan,body = prepare(pin,rec,binding)
            if proof is None:
                return prompt(plan)
            native = approve(rec,plan,proof)
            key = c.credential()
            if (b._binding(control,b._scope(rec),revision)!=binding
                    or prepare(pin,rec,binding)!=(plan,body)):
                raise ValueError("SUPPLEMENT_CHANGED")
            info = derive(plan)
            mark = dict(info=info,route=c.SSE,plan=plan,native=native,proof=proof,
                        digest=content_hash([c.SSE,info,body]),at=datetime.now(UTC).isoformat())
            wr.guard(pin,rec["discussion"])
            _atomic_json(sent,mark)
    return c.transmit(pin,rec,sent,received,mark,body,key)


def main():
    from .serve import workbench_registry
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("preview","dispatch"))
    p.add_argument("project")
    p.add_argument("task_ref")
    p.add_argument("--round",required=True)
    p.add_argument("--ownership-version",type=int,required=True)
    p.add_argument("--binding-revision",type=int,required=True)
    for flag in ("prompt-turn","prompt-id","approval-turn","approval-id"):
        p.add_argument("--"+flag)
    a = p.parse_args()
    registry = workbench_registry()
    pin = registry.resolve(a.project,a.ownership_version)
    base = b.assignment(pin,os.environ["CODEX_THREAD_ID"],task_ref=a.task_ref)
    if not base:
        raise ValueError("WORKFLOW_ASSIGNMENT_REQUIRED")
    proof = {k:getattr(a,k) for k in ("prompt_turn","prompt_id","approval_turn","approval_id")}
    result = manage(pin,base,b._controller(registry,pin,base),a.round,a.binding_revision,
                    proof if a.action=="dispatch" else None)
    print(result if isinstance(result,str) else canonical_json(result))


if __name__=="__main__":
    main()
