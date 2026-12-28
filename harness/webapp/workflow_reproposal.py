"""One owner-approved replacement generation for two unresolved proposal seats."""
import argparse
from datetime import datetime, UTC, timedelta
import os
from filelock import FileLock
from llm_materials.workflow.approval import canonical_json, content_hash
from llm_materials.routing.dispatch import _atomic_json
from . import workflow_round as wr, workflow_claude as b, workflow_gemini as c
from .workflow_handoff import _ledger_items, ledger, _native_root
from .workflow_owner_handoff import human_confirmation

SEATS = ("peer-2", "peer-3")


def scope(rec, binding, rows, expiry, *, route=c.ROUTE):
    item = rec["discussion"]
    pub = {r["public"]["stage"]: r["public"] for r in rows if not r.get("superseded_by")}
    a = pub["peer-1"]
    if (set(pub) != {"lead", "intent-confirmation", "evidence", "peer-1"}
            or any(r["native"].get("status") == "running" for r in rows if not r.get("superseded_by"))
            or not a.get("native_call_id") or not a.get("artifact") or not a.get("dispatch_id")
            or item.get("peer3") != route or item["state"] != "open"
            or binding["revision"] != item["binding_revision"]):
        raise ValueError("REPROPOSAL_STAGE_CHANGED")
    refs, payload = b._inputs(rows, binding["revision"], canonical_json(item["evidence"]), rolling=True)
    sources = {k:refs[k] for k in ("intent-confirmation", "evidence")}
    original = dict(item)
    original.pop("replacement", None)
    old = {k:wr.intent(original, k, sources, payload) for k in ("peer-1", *SEATS)}
    if (any(item["intents"][k] != wr.intent(item,k,sources,payload) for k in old)
            or any(a.get(k) != v for k,v in old["peer-1"].items())):
        raise ValueError("REPROPOSAL_INPUT_CHANGED")
    return dict(original=old, a_artifact=a["artifact"], a_call=a["native_call_id"],
                binding=content_hash(binding), trial=item.get("trial"), deadline=expiry,
                models=[binding["routes"]["peer-2"]["cli"]["model"], c.MODEL],
                budget={seat:1 for seat in SEATS}, previous="unknown_possibly_billable_excluded")


def prompt(plan):
    old = plan["original"]["peer-2"]
    return (f"重新共研 | {old['project_id']} | {old['task_ref']} | {old['round_id']} | 绑定 {old['binding_revision']}\n"
            f"沿用 A 和原证据 {old['evidence_hash']}。放弃 B、C 旧答复，即使迟到也不采纳。旧请求可能仍在运行或计费。\n"
            f"仅授权原渠道再次外发同一范围的提案材料。预算按工作台派发次数计，B {plan['models'][0]}、C {plan['models'][1]} 各 1 次。"
            "接受可能重复计费，客户端内部重试可能额外计费，不提供金额上限。禁止计算、提交及扩权。\n"
            f"有效至 {plan['deadline']}，原授权更早失效时立即停止。\n批准重新共研 {content_hash(plan)[:16]}")


def verify(rec, plan, proof):
    text = prompt(plan)
    if (set(proof) != {"prompt_turn", "prompt_id", "approval_turn", "approval_id"}
            or not all(proof.values()) or proof["prompt_turn"] == proof["approval_turn"]):
        raise ValueError("REPROPOSAL_DIRECT_REPLY_REQUIRED")
    native = human_confirmation(_native_root(), rec["thread"], proof["approval_turn"], proof["approval_id"],
        dict(turn=proof["prompt_turn"], message_id=proof["prompt_id"]),
        phrase=text.splitlines()[-1], expected_prompt=text)
    end = datetime.fromisoformat(plan["deadline"])
    if not end-timedelta(hours=24) <= datetime.fromisoformat(native["observed_at"]) <= datetime.now(UTC) < end:
        raise ValueError("REPROPOSAL_EXPIRED")
    return native


def guard(pin, rec, binding):
    item = rec.get("discussion", {})
    saved = item.get("replacement")
    if not saved:
        return
    wr.guard(pin, item)
    plan = scope(rec, binding, _ledger_items(pin, rec), saved["plan"]["deadline"])
    if plan != saved["plan"] or verify(rec, plan, saved["proof"]) != saved["native"]:
        raise ValueError("REPROPOSAL_GRANT_CHANGED")


def manage(pin, base, control, rid, revision, expiry, proof=None):
    path = wr.index(pin, base)
    with FileLock(str(path)+".lock", timeout=0):
        rec = wr.select(pin, base, rid, revision, write=True)
        item = rec["discussion"]
        if "replacement" in item:
            return {k:item["intents"][k]["dispatch_id"] for k in SEATS}
        if not item.get("peer3") or control.store.list_rounds(b._scope(rec)):
            raise ValueError("REPROPOSAL_UNAVAILABLE")
        end = datetime.fromisoformat(expiry)
        now = datetime.now(UTC)
        if not end.tzinfo or not now < end <= now+timedelta(hours=24):
            raise ValueError("REPROPOSAL_DEADLINE_REQUIRED")
        if item.get("trial") and end.timestamp() > item["trial"]["deadline_epoch"]:
            raise ValueError("REPROPOSAL_OUTSIDE_TRIAL")
        bp, stream = b._paths(pin,rec)
        with FileLock(str(bp)+".lock", timeout=0), FileLock(str(ledger(pin,rec))+".lock", timeout=0):
            binding = b._binding(control,b._scope(rec),revision)
            rows = _ledger_items(pin,rec)
            plan = scope(rec,binding,rows,end.astimezone(UTC).isoformat())
            _, _, state = b._attempt(bp,stream,rec)
            other = c.projection(pin,rec)
            if (not state or state.get("retry_of") or state.get("receipt") or state.get("delivery")
                    or b._event(state,binding,rec,rows)["status"] != "reconciling"
                    or not other or other["status"] != "reconciling"):
                raise ValueError("REPROPOSAL_UNRESOLVED_ONLY")
            if proof is None:
                return prompt(plan)
            native = verify(rec,plan,proof)
            data = wr.rounds(pin,base)
            if data[-1] != item or c.projection(pin,rec)["status"] != "reconciling":
                raise ValueError("REPROPOSAL_CHANGED")
            item["replacement"] = dict(plan=plan, proof=proof, native=native)
            for seat in SEATS:
                item["intents"][seat] = wr.successor(item, seat, plan["original"][seat])
            guard(pin,rec,b._binding(control,b._scope(rec),revision))
            if any(f.exists() for f in (*b._paths(pin,rec), *c.paths(pin,rec))):
                raise ValueError("REPROPOSAL_PATH_CONFLICT")
            data[-1] = item
            _atomic_json(path,data)
            return {k:item["intents"][k]["dispatch_id"] for k in SEATS}


def main():
    from .serve import workbench_registry
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["preview","apply"])
    p.add_argument("project")
    p.add_argument("task_ref")
    p.add_argument("--round",required=True)
    p.add_argument("--ownership-version",type=int,required=True)
    p.add_argument("--binding-revision",type=int,required=True)
    p.add_argument("--until",required=True)
    for flag in ("prompt-turn","prompt-id","approval-turn","approval-id"):
        p.add_argument("--"+flag)
    a = p.parse_args()
    registry = workbench_registry()
    pin = registry.resolve(a.project,a.ownership_version)
    base = b.assignment(pin,os.environ["CODEX_THREAD_ID"],task_ref=a.task_ref)
    if not base:
        raise ValueError("WORKFLOW_ASSIGNMENT_REQUIRED")
    proof = {k:getattr(a,k) for k in ("prompt_turn","prompt_id","approval_turn","approval_id")}
    result = manage(pin,base,b._controller(registry,pin,base),a.round,a.binding_revision,a.until,
                    proof if a.action=="apply" else None)
    print(result if isinstance(result,str) else canonical_json(result))


if __name__ == "__main__":
    main()
