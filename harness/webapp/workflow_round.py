"""Owner-chat rounds. A discussion never edits a scheduler or grants execution."""

import argparse
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

from filelock import FileLock
from llm_materials.routing.dispatch import _atomic_json
from llm_materials.workflow.approval import content_hash, canonical_json
from harness.services.mcp import scoped_path
from .local_tls import path_owner
from .workflow_native_spawn import task_name
from .workflow_assignment import assignment, active_assignment

FIRST = "round-1"


def trial_guard(pin, token):
    """Local discussion clock is an additional stop, never a submission check."""
    from llm_materials.storage.layout import StorageLayout
    from llm_materials.storage.event_store import EventStore
    from llm_materials.workflow.service import WorkflowService
    from llm_materials.workflow.research_authorization import (
        ResearchAuthorizationService,
        ResearchArtifactType,
    )

    service = ResearchAuthorizationService(
        WorkflowService(EventStore(StorageLayout(pin.state_root)))
    )
    active = service.active(pin.project_id)
    if not active:
        raise ValueError("WORKFLOW_TRIAL_INACTIVE")
    artifact, scope = active
    decisions = service._all(pin.project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_DECISION)
    decision = decisions[-1]
    d = decision.content
    trial = scope.trial_window
    rolling = getattr(trial, "rolling", None)
    if rolling:
        from llm_materials.workflow.rolling_trial import verify_chain, verify_binding

        verify_chain(decisions, trial)
        verify_binding(service, pin.project_id, rolling)
    if (
        not trial
        or (not rolling and d["actor"] != "user")
        or d["trial_id"] != trial.trial_id
        or d["trial_policy_hash"] != content_hash(trial.model_dump(mode="json"))
        or artifact.content_hash != token
    ):
        raise ValueError("WORKFLOW_TRIAL_SCOPE_MISMATCH")
    first = next(x.content for x in decisions if x.content.get("trial_id") == trial.trial_id)
    if (
        d["activated_epoch"] != first["activated_epoch"]
        or d["deadline_epoch"] != first["activated_epoch"] + trial.duration_seconds
        or not d["activated_epoch"] <= datetime.now(UTC).timestamp() < d["deadline_epoch"]
    ):
        raise ValueError("WORKFLOW_TRIAL_EXPIRED")
    return dict(
        trial_id=trial.trial_id,
        scope_hash=token,
        decision_hash=decision.content_hash,
        deadline_epoch=d["deadline_epoch"],
        activated_epoch=d["activated_epoch"],
        slot_limit=trial.slot_limit,
        task_limit=trial.task_limit,
    )


def guard(pin, item):
    if item.get("trial") and trial_guard(pin, item["trial"]["scope_hash"]) != item["trial"]:
        raise ValueError("WORKFLOW_TRIAL_CHANGED")


def index(pin, record):
    from .workflow_handoff import ledger

    base = ledger(pin, record).parent
    return scoped_path(base / (record["task_ref"] + ".discussion-rounds.json"), base)


def peers(item):
    return ("peer-1", "peer-2", "peer-3") if item and item.get("peer3") else ("peer-1", "peer-2")


def rounds(pin, record):
    path = index(pin, record)
    if not path.exists():
        return []
    if path_owner(path) != record["owner"]:
        raise ValueError("WORKFLOW_ROUND_OWNER")
    data = json.loads(path.read_bytes())
    for number, item in enumerate(data, 1):
        if "peer3" in item or "peer-3" in item.get("intents", {}):
            from .workflow_gemini import ROUTE, SSE
            if (item.get("peer3") not in (ROUTE, SSE)
                    or item.get("sse_route_hash") != (content_hash(SSE) if item.get("peer3")==SSE else None)):
                raise ValueError("GEMINI_BINDING_CHANGED")
        if (
            item["round_id"] != f"round-{number}"
            or any(item[k] != record[k] for k in ("task_ref", "project_id", "ownership_version"))
            or item["evidence_hash"] != content_hash(item["evidence"])
        ):
            raise ValueError("WORKFLOW_ROUND_MISMATCH")
    return data


def select(pin, record, rid, revision=None, write=False):
    data = rounds(pin, record)
    if not rid and data and write:
        raise ValueError("WORKFLOW_ROUND_REQUIRED")
    if not rid:
        rid = FIRST
    if rid == FIRST and (not data or data[0]["state"] == "legacy"):
        return record
    item = next((x for x in data if x["round_id"] == rid), None)
    if not item or revision is not None and item["binding_revision"] != revision:
        raise ValueError("WORKFLOW_ROUND_MISMATCH")
    if write:
        guard(pin, item)
    if write and item["state"] != "open":
        raise ValueError("WORKFLOW_ROUND_CLOSED")
    return dict(record, discussion=item)


def suffix(record):
    return "." + record["discussion"]["round_id"] if "discussion" in record else ""


def stamp(record, public, native, rows):
    item = record.get("discussion")
    if not item:
        return
    if datetime.fromisoformat(native["observed_at"]) < datetime.fromisoformat(item["opened_at"]):
        raise ValueError("WORKFLOW_ROUND_STALE_RECEIPT")
    seat = public["stage"]
    if seat in ("lead", "synthesis") and [
        line for line in native["body"].splitlines() if line.startswith("WORKFLOW_ROUND=")
    ] != ["WORKFLOW_ROUND=" + item["round_id"]]:
        raise ValueError("WORKFLOW_OWNER_ROUND_REQUIRED")
    info = item["intents"].get(seat)
    if seat in {"lead", "synthesis", "intent-confirmation", "confirmation"}:
        info = intent(
            item,
            seat,
            {
                r["stage"]: r["artifact"]
                for r in rows
                if r["stage"] in public["sources"] and r.get("artifact")
            },
        )
    elif not info or set(info["upstream"]) != set(public["sources"]):
        raise ValueError("WORKFLOW_ROUND_INTENT_REQUIRED")
    public.update(info)


def intent(item, seat, upstream, payload=None):
    info = {
        k: item[k]
        for k in (
            "project_id",
            "ownership_version",
            "task_ref",
            "binding_revision",
            "round_id",
            "evidence_hash",
        )
    }
    info.update(seat=seat, upstream=upstream)
    if seat == "peer-3" and "sse_route_hash" in item:
        info["sse_route_hash"] = item["sse_route_hash"]
    info["input_hash"] = content_hash([info, payload])
    return successor(item, seat, dict(info, dispatch_id=content_hash(info)))


def successor(item, seat, original):
    if seat not in ("peer-2","peer-3") or "replacement" not in item:
        return original
    plan = item["replacement"]["plan"]
    if plan["original"][seat] != original or plan["budget"] != {"peer-2":1,"peer-3":1}:
        raise ValueError("REPROPOSAL_INPUT_CHANGED")
    data = dict(original, replaces_dispatch_id=original["dispatch_id"], grant_hash=content_hash(plan))
    del data["dispatch_id"]
    return dict(data, dispatch_id=content_hash(data))


def start(data, record, revision, rid, evidence, batches, legacy):
    if (
        not isinstance(evidence, dict)
        or not isinstance(evidence.get("new"), str)
        or not evidence["new"].strip()
    ):
        raise ValueError("WORKFLOW_NEW_EVIDENCE_REQUIRED")
    if len(canonical_json(evidence)) > 7500 or not all(
        re.fullmatch(r"[\w.-]{1,90}", x) for x in batches
    ):
        raise ValueError("WORKFLOW_ROUND_INPUT_INVALID")
    signature = content_hash(evidence)
    if not data and legacy:
        data.append(
            dict(
                {k: record[k] for k in ("task_ref", "project_id", "ownership_version")},
                round_id=FIRST,
                binding_revision=revision,
                state="legacy",
                batches=[],
                evidence={},
                evidence_hash=content_hash({}),
                intents={},
            )
        )
    for row in data:
        if row["round_id"] == rid:
            if (row["evidence_hash"], row["binding_revision"], row["batches"]) != (
                signature,
                revision,
                batches,
            ):
                raise ValueError("WORKFLOW_ROUND_CONFLICT")
            return row
        if row["evidence"].get("new", "").strip() == evidence["new"].strip():
            raise ValueError("WORKFLOW_NO_NEW_EVIDENCE")
    if rid != f"round-{len(data) + 1}":
        raise ValueError("WORKFLOW_EXPECT_NEXT_ROUND")
    item = dict(
        {k: record[k] for k in ("task_ref", "project_id", "ownership_version")},
        round_id=rid,
        binding_revision=revision,
        state="open",
        batches=batches,
        evidence=evidence,
        evidence_hash=signature,
        intents={},
        opened_at=datetime.now(UTC).isoformat(),
    )
    data.append(item)
    return item


def next_actions(pin, item, events, raw):
    """Owner host drives continuation. No calls or approval writes during recovery."""
    if not item:
        return [{"action": "legacy"}]
    if item["state"] == "closed":
        return [{"action": "await_new_evidence"}]
    by_seat = {e["stage"]: e for e in events}
    tracking = {r["public"]["stage"] for r in raw if r["native"].get("status") == "running"}
    for group in [
        ("lead",),
        ("intent-confirmation",),
        ("evidence",),
        peers(item),
        ("synthesis",),
        ("confirmation",),
        ("engineer",),
        ("review",),
        ("acceptance",),
    ]:
        pending = []
        for seat in group:
            if seat == "review" and item.get("skip_review"):
                continue
            event = by_seat.get(seat, {})
            if seat in tracking:
                action = "recover_only"
            elif event.get("artifact"):
                continue
            elif seat in item["intents"] or event:
                action = "recover_only"
            elif seat in ("intent-confirmation", "confirmation"):
                action = "delegated_decision" if item.get("trial") else "confirm"
            elif seat in ("lead", "synthesis"):
                action = "owner_message"
            else:
                action = "prepare"
            pending.append(dict(seat=seat, action=action))
        if pending:
            try:
                guard(pin, item)
            except ValueError as error:
                for step in pending:
                    if step["action"] != "recover_only":
                        step.update(action="paused", reason=str(error))
            return pending
    if "delivery" in item:
        from harness.services.lead.branch_delivery import delivery_status
        from harness.services.lead.research_branches import project_dir
        status = delivery_status(project_dir(pin),item,by_seat["acceptance"]["artifact"])["status"]
        if status != "verified":
            return [{"action": "recover-delivery" if status=="reconciling" else "delivery-status",
                     "reason": status}]
    return [{"action": "complete"}]



def _deliver(pin, record, item, events, raw, action, approval, *, batch_authorize=None):
    from .workflow_handoff import _native_root
    from .workflow_owner_handoff import human_confirmation
    from harness.services.lead.research_branches import project_dir, resolve_target
    from harness.services.lead import branch_delivery as bd

    project = project_dir(pin)
    target = resolve_target(pin, record)
    if not target:
        raise ValueError("BRANCH_REQUIRED")
    done = {row["stage"]:row for row in events if row.get("artifact")}
    accepted = done.get("acceptance")
    if not accepted:
        raise ValueError("WORKFLOW_ACCEPTANCE_REQUIRED")
    artifact = accepted["artifact"]
    if action == "delivery-status":
        return bd.delivery_status(project,item,artifact)
    if any(r["native"].get("status") == "running" and not r.get("superseded_by") for r in raw):
        raise ValueError("WORKFLOW_FINAL_RECEIPT_REQUIRED")
    required = {"intent-confirmation","confirmation","engineer","synthesis"}
    if not item.get("skip_review"):
        required.add("review")
    if (not required <= done.keys()
            or any(done[name].get("status") != "accepted" for name in ("intent-confirmation","confirmation"))):
        raise ValueError("WORKFLOW_APPROVAL_SOURCE_REQUIRED")
    rows = [r for r in raw if not r.get("superseded_by") and r["public"]["stage"] == "acceptance"
            and r["public"].get("artifact") == artifact]
    if len(rows) != 1 or "body" not in rows[0]["native"]:
        raise ValueError("WORKFLOW_ACCEPTANCE_REQUIRED")

    def authorize(key, previous):
        active = active_assignment(pin,record["thread"])
        if not active or active["task_ref"] != record["task_ref"]:
            raise ValueError("WORKFLOW_ASSIGNMENT_MISMATCH")
        guard(pin,item)
        if batch_authorize is not None:
            return batch_authorize(key, rows[0]["native"]["body"])
        proof = previous["proof"] if previous else approval
        if not proof or not all(proof.values()):
            raise ValueError("REPORT_DECISION_REQUIRED")
        decision = human_confirmation(
            _native_root(), record["thread"], proof["approval_turn"], proof["approval_id"],
            {"turn":proof["prompt_turn"],"message_id":proof["prompt_id"]},
            phrase="确认更新分支报告 " + content_hash(key),
        )
        return dict(decision_ref="user:" + content_hash(decision),proof=proof)

    from harness.services.lead.branch_evidence import record_origin
    receipt = bd.publish(project,item,artifact,rows[0]["native"]["body"], authorize=authorize,
                         recover=action == "recover-delivery")
    record_origin(pin, task_ref=item["task_ref"], round_id=item["round_id"],
                  source_ref=target["report_relpath"], source_sha256=receipt["after_sha256"],
                  stage="acceptance")
    return receipt

def manage(pin, record, binding, action, rid, evidence=None, batches=None, seat=None, trial=None, approval=None, peer3=False, peer3_sse=False):
    from .workflow_handoff import read_handoffs, _ledger_items, ledger
    from .workflow_claude import _inputs

    path = index(pin, record)
    revision = binding["revision"]
    if action in ("status", "resume"):
        data = rounds(pin, record)
        rid = rid or (data[-1]["round_id"] if data else FIRST)
        rec = select(pin, record, rid)
        events = read_handoffs(pin, rec)
        result = dict(round_id=rid, rounds=data, handoffs=events)
        if action == "resume":
            item = rec.get("discussion")
            if item and item["binding_revision"] != revision:
                raise ValueError("WORKFLOW_BINDING_CHANGED")
            result["next_actions"] = next_actions(pin, item, events, _ledger_items(pin, rec))
        return result
    with FileLock(str(path) + ".lock"):
        data = rounds(pin, record)
        if action == "link":
            rec = select(pin, record, rid, revision)
            if not batches or not all(re.fullmatch(r"[\w.-]{1,90}", b) for b in batches):
                raise ValueError("WORKFLOW_BATCH_REQUIRED")
            item = next((x for x in data if x["round_id"] == rid), None)
            if item is None:
                raise ValueError("WORKFLOW_ROUND_REQUIRED")
            item["linked_batches"] = list(
                dict.fromkeys([*item.get("linked_batches", []), *batches])
            )
            _atomic_json(path, data)
            return item
        if action == "start":
            from harness.services.lead.research_branches import resolve_target
            if record.get("branch_id"):
                target = resolve_target(pin,record)
                evidence = dict(evidence or {}, research_branch=target["branch_id"],
                                report_target=target["target_digest"])
            old_size = len(data)
            item = start(
                data,
                record,
                revision,
                rid,
                evidence,
                batches or [],
                bool(_ledger_items(pin, record)),
            )
            if peer3_sse and not peer3:
                raise ValueError("GEMINI_NOT_BOUND")
            if peer3 and len(data) > old_size:
                from .workflow_gemini import ROUTE, SSE
                if any(binding["routes"][s]["cli"]["model"] == ROUTE["model"] for s in ("peer-1","peer-2")):
                    raise ValueError("PEERS_REQUIRE_DIFFERENT_MODELS")
                item["peer3"] = (SSE if peer3_sse else ROUTE).copy()
                if peer3_sse:
                    item["sse_route_hash"] = content_hash(SSE)
            if len(data) == old_size:
                if peer3 != bool(item.get("peer3")) or peer3_sse != ("sse_route_hash" in item):
                    raise ValueError("WORKFLOW_ROUND_CONFLICT")
                if item.get("trial", {}).get("scope_hash") != trial:
                    raise ValueError("WORKFLOW_ROUND_CONFLICT")
                return item
            if record.get("branch_id"):
                from harness.services.lead.branch_delivery import freeze
                from harness.services.lead.research_branches import project_dir
                freeze(project_dir(pin),item)
            active = active_assignment(pin, record["thread"])
            item["skip_review"] = bool(
                active and active["task_ref"] == record["task_ref"] and active["skip_review"]
            )
            if trial:
                item["trial"] = trial_guard(pin, trial)
            if len(data) > 1 and data[-2]["state"] == "open":
                previous = select(pin, record, data[-2]["round_id"])
                if not any(
                    x["public"]["stage"] == "confirmation" for x in _ledger_items(pin, previous)
                ):
                    raise ValueError("WORKFLOW_PREVIOUS_PLAN_UNCONFIRMED")
            _atomic_json(path, data)
            return item
        rec = select(pin, record, rid, revision)
        item = next((x for x in data if x["round_id"] == rid and x["state"] != "legacy"), None)
        if not item:
            raise ValueError("WORKFLOW_ROUND_REQUIRED")
        with FileLock(str(ledger(pin, rec)) + ".lock"):
            events = read_handoffs(pin, rec)
            done = {r["stage"]: r["artifact"] for r in events if r.get("artifact")}
            tracked = {
                r["public"]["stage"]
                for r in _ledger_items(pin, rec)
                if r["native"].get("status") == "running"
            }
            if action in ("delivery-status","publish-delivery","recover-delivery"):
                return _deliver(pin,record,item,events,_ledger_items(pin,rec),action,approval)
            if action == "complete":
                if tracked:
                    raise ValueError("WORKFLOW_FINAL_RECEIPT_REQUIRED")
                if item["state"] == "closed":
                    return item
                if "acceptance" not in done:
                    raise ValueError("WORKFLOW_ACCEPTANCE_REQUIRED")
                from harness.services.lead.branch_delivery import require_verified_delivery
                from harness.services.lead.research_branches import project_dir
                receipt = require_verified_delivery(project_dir(pin),item,done["acceptance"])
                if receipt:
                    item.update(delivery_ref=receipt["delivery_ref"], closed_at=datetime.now(UTC).isoformat())
                item.update(state="closed", report=done["acceptance"])
                _atomic_json(path, data)
                return item
            guard(pin, item)
            if seat == "peer-3" and item.get("peer3"):
                binding = dict(binding, routes={**binding["routes"], seat: {"cli": item["peer3"]}})
            if item["state"] != "open" or seat not in binding["routes"]:
                raise ValueError("WORKFLOW_ROUND_SEAT_UNAVAILABLE")
            requires = {
                "evidence": ["lead", "intent-confirmation"],
                "peer-1": ["intent-confirmation", "evidence"],
                "peer-2": ["intent-confirmation", "evidence"],
                "peer-3": ["intent-confirmation", "evidence"],
                "engineer": ["intent-confirmation", "confirmation", "synthesis"],
                "review": ["intent-confirmation", "confirmation", "engineer"],
                "acceptance": ["intent-confirmation", "confirmation", "engineer", "review"],
            }
            if item.get("skip_review"):
                requires.pop("review")
                requires["acceptance"].remove("review")
            if seat not in requires or not set(requires[seat]) <= done.keys():
                raise ValueError("WORKFLOW_HANDOFF_SOURCE_UNKNOWN")
            if tracked.intersection(requires[seat]):
                raise ValueError("WORKFLOW_FINAL_RECEIPT_REQUIRED")
            approved = {
                r["stage"]
                for r in events
                if r.get("status") == "accepted" and r.get("binding_revision") == revision
            }
            if not (set(requires[seat]) & {"intent-confirmation", "confirmation"}) <= approved:
                raise ValueError("WORKFLOW_USER_CONFIRMATION_REQUIRED")
            sources = {s: done[s] for s in requires[seat]}
            payload = item["evidence"]
            if seat == "acceptance" and "delivery" in item:
                payload = dict(payload, report_instruction="只交付完整 Markdown 报告，以 # 标题开始，保留来源和相对图表链接，不直接写入文件。")
            if (
                seat.startswith("peer-")
                or seat == "review"
                and binding["routes"][seat]["cli"]["channel"] == "claude"
            ):
                rows = _ledger_items(pin, rec)
                _, payload = _inputs(rows, revision, canonical_json(payload), rolling=True)
                if seat == "review":
                    from .workflow_claude import _shareable_text, _has_private_text

                    by_stage = {r["public"]["stage"]: r for r in rows if not r.get("superseded_by")}
                    for name in ("synthesis", "confirmation", "engineer"):
                        payload[name] = _shareable_text(by_stage[name]["native"]["body"])
                    if _has_private_text(payload) or len(canonical_json(payload)) > 48000:
                        raise ValueError("WORKFLOW_CLI_INPUT_NOT_SHAREABLE")
            info = intent(item, seat, sources, payload)
            prior = item["intents"].get(seat)
            if prior and info != prior:
                raise ValueError("WORKFLOW_ROUND_INPUT_CHANGED")
            item["intents"][seat] = info
            _atomic_json(path, data)
            return dict(
                info,
                marker="WORKFLOW_DISPATCH=" + info["dispatch_id"],
                **({"task_name": task_name(info["dispatch_id"])}
                   if binding["routes"][seat]["cli"].get("channel") == "codex-native" else {}),
                action="recover_only" if prior else "dispatch_once",
                payload=payload,
                model=binding["routes"][seat]["cli"]["model"],
                effort=binding["routes"][seat]["cli"].get("effort"),
                channel=binding["routes"][seat]["cli"].get("channel"),
            )


def main():
    from .serve import workbench_registry
    from .workflow_claude import _controller, _scope, _binding

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["start", "status", "resume", "complete", "prepare", "link", "delivery-status", "publish-delivery", "recover-delivery"])
    p.add_argument("project")
    p.add_argument("task_ref")
    p.add_argument("--ownership-version", type=int, required=True)
    p.add_argument("--binding-revision", type=int, required=True)
    p.add_argument("--round", dest="rid")
    p.add_argument("--trial-scope")
    p.add_argument("--seat")
    p.add_argument("--peer-3-sse", action="store_true", help="Freeze Gemini SSE on a new --peer-3 round")
    p.add_argument("--peer-3",action="store_true",help="Bind Gemini Neon to this new round")
    p.add_argument("--batch", action="append")
    p.add_argument("--evidence", type=Path)
    for flag in ("prompt-turn","prompt-id","approval-turn","approval-id"):
        p.add_argument("--" + flag)
    a = p.parse_args()
    if a.peer_3_sse and not a.peer_3:
        p.error("--peer-3-sse requires --peer-3")
    if a.peer_3 and a.action != "start":
        p.error("--peer-3 requires start")
    registry = workbench_registry()
    pin = registry.resolve(a.project, a.ownership_version)
    record = assignment(pin, os.environ["CODEX_THREAD_ID"], task_ref=a.task_ref)
    if not record:
        raise ValueError("WORKFLOW_ASSIGNMENT_REQUIRED")
    control = _controller(registry, pin, record)
    scope = _scope(record)
    binding = _binding(control, scope, a.binding_revision)
    if control.store.list_rounds(scope) and a.action not in ("status", "resume"):
        raise ValueError("WORKFLOW_OTHER_RUNNER_ACTIVE")
    print(
        json.dumps(
            manage(
                pin,
                record,
                binding,
                a.action,
                a.rid,
                json.loads(a.evidence.read_text("utf-8-sig")) if a.evidence else None,
                a.batch,
                a.seat,
                a.trial_scope,
                {k:getattr(a,k) for k in ("prompt_turn","prompt_id","approval_turn","approval_id")},
                peer3=a.peer_3, peer3_sse=a.peer_3_sse,
            ),
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
