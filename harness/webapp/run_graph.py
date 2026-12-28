"""Project a bound run's frozen plan and committed event watermark.

Registration lives in the formal pin's collaboration_runs list. Each entry binds
workspace_id, id, label, plan and ledger. File descriptors contain path (relative
to the bound artifact root), version and sha256. Optional sources bind receipts
by opaque ID, node, target and attempt. No directory scanning or driver execution.
"""

import json
import re
from collections import defaultdict
from graphlib import TopologicalSorter
from hashlib import sha256

from llm_materials.contracts.execution import ApprovalRecord
from llm_materials.routing.codex_policy import Persona
from llm_materials.storage.event_store import EventStore
from llm_materials.workflow.approval import canonical_json, content_hash

from harness.services.collaboration_events import lead_review_id, live_ledger_path
from harness.services.lead.driver import (
    PUBLIC_PILOT_MODEL,
    LeadDecision,
    LeadDriver,
    LeadPlan,
    _Handoff,
)
from harness.services.workbench_collaboration import (
    project_execution_snapshot,
    project_workflow_facts,
    verify_freeze,
)

from .contracts import JSON_LIMIT, Fault, Feed, Graph, check_public
from .knowledge import decode_cursor, encode_cursor
from .project_files import read_bytes
from .source_catalog import DIGEST

ID = re.compile(r"[\w][\w.:@-]{0,159}")
BINDING = ("workspace_id", "project_id", "ownership_version", "run_id")
LINKS = ("dispatch_id", "review_item_id", "logical_task_id")
FAILURES = {"failed", "revoked", "timeout", "submission_unknown"}
MISSING = (None, "uncorrelated")


def cover(reason=None, status=None):
    return {"status": status or ("partial" if reason else "ready"), "reason": reason, "as_of": None}


def public(contract, data):
    doc = canonical_json(data)
    if len(doc.encode()) > JSON_LIMIT:
        raise Fault(413)
    return contract.model_validate_json(doc).model_dump(mode="json", by_alias=True)


def read_registered(root, descriptor):
    raw = read_bytes(root, descriptor["path"])
    if not descriptor.get("version") or sha256(raw).hexdigest() != descriptor["sha256"]:
        raise Fault(409, "STALE_READ")
    return raw


def reference(descriptor, source_id, locator):
    return {
        "source_id": source_id,
        "version": str(descriptor["version"]),
        "sha256": descriptor["sha256"],
        "locator": locator,
    }


def same_scope(data, scope):
    return all(data.get(key) == value for key, value in scope.items()) and (
        type(data.get("ownership_version")) is int
    )


def index_events(ledger, scope):
    """Only contiguous, uncontested sequences can advance the feed cursor."""
    if not same_scope(ledger, scope):
        raise Fault(404)
    lo, hi = ledger["first_seq"], ledger["last_seq"]
    if type(lo) is not int or type(hi) is not int or not (1 <= lo <= hi + 1 <= 2**53):
        raise ValueError("invalid event watermark")
    events, conflicts = {}, set()
    for row in ledger["events"]:
        seq = row.get("seq")
        if seq is None or not same_scope(row, scope):
            continue
        if type(seq) is not int or not lo <= seq <= hi:
            raise ValueError("invalid event sequence")
        if seq in events and content_hash(events[seq]) != content_hash(row):
            conflicts.add(seq)
        events[seq] = row
    ordered = []
    triggers = {}
    contiguous_count = 0
    for expected, seq in enumerate(sorted(events), lo):
        if expected != seq or seq in conflicts:
            break
        row = events[seq]
        trigger = row.get("trigger")
        if trigger is not None:
            if not isinstance(trigger, str) or not trigger:
                raise ValueError("invalid run trigger")
            digest = content_hash({key: value for key, value in row.items() if key != "seq"})
            if trigger in triggers:
                if triggers[trigger] != digest:
                    return ordered, "conflict"
                contiguous_count += 1
                continue
            triggers[trigger] = digest
        ordered.append(row)
        contiguous_count += 1
    if conflicts:
        return ordered, "conflict"
    return ordered, None if contiguous_count == hi - lo + 1 else "missing_sequence"


def lead_plan(body, scope, *, live=False, co_research_layout=False):
    plan = LeadPlan.model_validate_json(body)
    if plan.public_pilot and not live:
        raise ValueError("public pilot requires an explicitly bound live ledger")
    if (plan.project_id, plan.plan_id) != (scope["project_id"], scope["run_id"]):
        raise Fault(404)
    nodes, edges = [], []
    for task, (req,) in zip(plan.tasks, LeadDriver.dispatch_plan(plan).batches, strict=True):
        if nodes and not co_research_layout:
            edges.append(
                {"from": nodes[-1]["id"], "to": req.dispatch_id, "kind": "forward", "label": None}
            )
        nodes.append(
            dict(
                id=req.dispatch_id,
                title="派工登记",
                kind="system",
                execution_kind="deterministic",
                acceptance="dispatch_registration",
                target_sha256=content_hash(task),
                attempts=[{"number": 1, "dispatch_id": req.dispatch_id}],
            )
        )
        edges.append(
            {"from": req.dispatch_id, "to": task.task_id, "kind": "forward", "label": None}
        )
        nodes.append(
            dict(
                id=task.task_id,
                title=task.objective,
                criteria=list(task.acceptance_criteria),
                kind="step",
                execution_kind="model",
                persona=task.role.value if live else "engineer",
                tier=None,
                requested_model=req.model,
                public_pilot=bool(plan.public_pilot),
                acceptance="engineering_candidate",
                target_sha256=content_hash(task),
                attempts=[
                    {
                        "number": 1,
                        "dispatch_id": req.dispatch_id,
                        "request_sha256": content_hash(req),
                    }
                ],
            )
        )
    if live:
        previous = nodes[-1]
        review = lead_review_id(plan.plan_id)
        nodes.append(
            dict(
                id=review,
                title="科研负责人确认",
                kind="gate",
                gate="review",
                execution_kind="human",
                target_sha256=previous["target_sha256"],
                previous_task=previous["id"],
                attempts=previous["attempts"],
            )
        )
        edges.append({"from": previous["id"], "to": review, "kind": "forward", "label": None})
    if co_research_layout:
        if not live or len(plan.tasks) != 2:
            raise ValueError("co-research layout requires a live two-review plan")
        identities = ("研究 Agent A", "研究 Agent B")
        review = nodes[-1]
        review.update(title="收敛方案，等你批准", persona="方案确认")
        digest = content_hash(plan)
        before = dict(id="evidence", title="理解任务，确认范围", persona="项目负责人 Agent",
                      kind="step", execution_kind="human", target_sha256=digest)
        nodes[0]["title"] = "知识与工具 Agent"
        edges.pop()
        for index, task in enumerate(plan.tasks):
            node = nodes[index * 2 + 1]
            node["persona"] = identities[index]
            node["requested_model"] = None
            edges.extend([
                {"from": before["id"], "to": nodes[index * 2]["id"], "kind": "forward", "label": None},
                {"from": task.task_id, "to": review["id"], "kind": "forward", "label": None},
            ])
        nodes.insert(0, before)
        previous = review["id"]
        for key, title, persona in (
            ("engineer-execution", "按批准清单实施", "工程师 Agent"),
            ("acceptance-report", "验收结果，交付报告", "验收 Agent"),
            ("rsi", "沉淀知识与工具", "RSI Agent"),
        ):
            nodes.append(dict(id=key, title=title, persona=persona, kind="step",
                              execution_kind="human", target_sha256=digest))
            edges.append({"from": previous, "to": key, "kind": "forward", "label": None})
            previous = key
        edges.append({"from": "rsi", "to": before["id"], "kind": "manual_return", "label": "复盘回到负责人"})
    return dict(scope, nodes=nodes, edges=edges)


def topology(plan):
    nodes = {}
    order = TopologicalSorter()
    for node in plan["nodes"]:
        key = node["id"]
        if not ID.fullmatch(key) or key in nodes or not DIGEST.fullmatch(node["target_sha256"]):
            raise ValueError("invalid frozen node")
        nodes[key] = node
        order.add(key)
    for edge in plan["edges"]:
        origin, target = edge["from"], edge["to"]
        if origin not in nodes or target not in nodes:
            raise ValueError("unknown edge endpoint")
        if edge["kind"] == "forward":
            order.add(target, origin)
        elif edge["kind"] != "manual_return" or target != "evidence":
            raise ValueError("invalid return edge")
    order.prepare()
    return nodes


def verified_public_proposal(root, handoff):
    from harness.services.lead.public_pilot import ARTIFACT_REF, PRIVATE_MARKERS, Proposal

    result = handoff.result
    receipt = result.receipts
    if not receipt.provider_request_id or not receipt.provider_model:
        return None
    digest = result.output.get("artifacts", {}).get(ARTIFACT_REF)
    if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
        return None
    try:
        raw = read_bytes(root, f"routing/lead/public-pilot/{result.dispatch_id}.json")
        artifact = json.loads(raw)
        if (
            set(artifact) != {"provider_request_id", "provider_model", "proposal"}
            or artifact["provider_request_id"] != receipt.provider_request_id
            or artifact["provider_model"] != receipt.provider_model
        ):
            return None
        candidate = Proposal.model_validate(artifact["proposal"])
        if content_hash(candidate) != digest:
            return None
        text = " ".join(f"{candidate.proposal} 局限：{candidate.limitations}".split())
        if PRIVATE_MARKERS.search(text):
            return None
        check_public(text)
    except (Fault, KeyError, TypeError, ValueError):
        return None
    return text[:300] + ("…" if len(text) > 300 else ""), sha256(raw).hexdigest()


def receipts(root, registered, event, node, attempt, scope):
    """Resolve only explicit producer relations. Unrelated approvals are invisible."""
    found, refs = {}, []
    linked = set(event.get("source_ids", []))
    linked.update(
        key for key, source in registered.items() if source.get("event_seq") == event["seq"]
    )
    for key in sorted(linked):
        desc = registered.get(key)
        if desc is None or any(
            desc.get(k) != event.get(k) for k in ("node_id", "target_sha256", "attempt")
        ):
            continue
        if any(desc.get(k) != attempt.get(k) for k in LINKS):
            continue
        raw = read_registered(root, desc)
        kind = desc["kind"]
        locator = "record"
        if kind == "workflow":
            events = EventStore.validated_events(scope["project_id"], raw)
            workflow = project_workflow_facts(scope["project_id"], events)
            revision = desc.get("event_revision")
            if (
                workflow["status"] != "ready"
                or type(revision) is not int
                or not 1 <= revision <= workflow["revision"]
            ):
                continue
            native = events[revision - 1]
            if (
                native.event_hash != event.get("workflow_event_hash")
                or not same_scope(native.payload, scope)
                or any(
                    native.payload.get(k) != event.get(k)
                    for k in ("target_sha256", "attempt", "node_id", *LINKS)
                )
            ):
                continue
            locator = f"revision:{revision}"
        elif kind == "handoff":
            handoff = _Handoff.model_validate_json(raw)
            result = handoff.result
            if (
                handoff.request.dispatch_id != attempt.get("dispatch_id")
                or content_hash(handoff.request) != attempt.get("request_sha256")
                or result is None
                or result.dispatch_id != handoff.request.dispatch_id
                or result.receipts.requested_model != handoff.request.model
                or result.receipts.requested_effort != handoff.request.reasoning_effort
                or not LeadDriver.verifies_host_identity(handoff.request, result.receipts)
                or (
                    event.get("output_sha256") is not None
                    and event["output_sha256"] != content_hash(result.output)
                )
            ):
                continue
            checks = result.output.get("checks")
            if not result.receipts.simulated and isinstance(checks, dict):
                found["checks"] = {k: v for k, v in checks.items() if type(v) is bool}
            model = result.receipts.actual_model
            if model and result.receipts.identity_source_ref and not result.receipts.simulated:
                found["actual_model"] = model
                call_id = result.receipts.provider_request_id or result.receipts.invocation_id
                if call_id:
                    found["call"] = (call_id, model)
            if handoff.request.model == PUBLIC_PILOT_MODEL and node.get("public_pilot"):
                verified = verified_public_proposal(root, handoff)
                if verified:
                    found["proposal_summary"], digest = verified
                    refs.append(
                        reference(
                            {"version": str(event["seq"]), "sha256": digest},
                            "public-proposal",
                            "proposal",
                        )
                    )
        elif kind in {"lead_decision", "lead_wait"}:
            decision = LeadDecision.model_validate_json(raw)
            if (
                decision.dispatch_id != attempt.get("dispatch_id")
                or decision.task_id != node.get("previous_task", node["id"])
                or content_hash(decision) != event.get("decision_sha256")
            ):
                continue
            if decision.status == "advance":
                if kind == "lead_wait" and node.get("previous_task"):
                    found["waiting"] = True
                elif node.get("acceptance") == "engineering_candidate":
                    found["accepted"] = True
        elif kind == "approval":
            approval = ApprovalRecord.model_validate_json(raw)
            if (
                approval.project_id != scope["project_id"]
                or node.get("gate") != "compute"
                or approval.stage.value != node.get("approval_stage")
                or approval.stage.value not in {"start", "submission"}
                or approval.artifact_version != node.get("target_version")
                or approval.artifact_hash != node["target_sha256"]
                or desc.get("current") is not True
                or not node.get("permissions_ref")
                or desc.get("permissions_ref") != node["permissions_ref"]
            ):
                continue
            found["approved"] = True
        elif kind == "execution_snapshot":
            # Scheduler and scientific counts have separate definitions. Neither is
            # sufficient evidence of this specific node passing or running.
            fact = project_execution_snapshot(
                raw, {"version": int(desc["version"]), "sha256": desc["sha256"]}
            )
            if fact["status"] not in {"partial", "ready"}:
                continue
        else:
            obj = json.loads(raw)
            if not same_scope(obj, scope) or any(
                obj.get(k) != event.get(k) for k in ("target_sha256", "attempt", "node_id", *LINKS)
            ):
                continue
            if (
                kind == "review"
                and node.get("gate") == "supplement"
                and attempt.get("review_item_id")
                or kind == "authorization_request"
                and node.get("gate") == "compute"
            ):
                found["waiting"] = obj.get("status") == "pending"
            elif kind == "acceptance" and node["kind"] != "gate" and node.get("acceptance"):
                found["accepted"] = (
                    obj.get("status") == "accepted" and obj.get("criterion") == node["acceptance"]
                )
            elif kind != "artifact":
                continue
        refs.append(reference(desc, key, locator))
    return found, refs


def linked_case_scores(root, descriptors, calls):
    scores = []
    if not calls:
        return scores
    for desc in descriptors:
        report = json.loads(read_registered(root, desc))
        for i, bank in enumerate(report["banks"]):
            for j, row in enumerate(bank["rows"]):
                if row.get("status") != "scored" or type(row.get("score")) is not int or row["score"] < 0:
                    continue
                if any(c.get("role") == "author" and (c.get("response_id"), c.get("actual_model")) in calls
                       for c in row.get("provider_calls", [])):
                    scores.append(dict(bank=bank["bank"], case_id=row["case_id"], points=row["score"],
                                       source=reference(desc, "benchmark-score", f"/banks/{i}/rows/{j}")))
    return scores


def attempt_state(node, facts, complete):
    state, reason = MISSING
    terminal = False
    actual_model = None
    refs = []
    for event, proof, source_refs in facts:
        typ = event["event_type"]
        actual_model = proof.get("actual_model", actual_model)
        if typ in FAILURES:
            state, reason, terminal = None, typ, True
        elif terminal:
            continue
        elif (
            (
                typ == "dispatch_frozen"
                and node.get("acceptance") == "dispatch_registration"
                and node["execution_kind"] == "deterministic"
                and event.get("dispatch_id")
                and event.get("dispatch_ids") == [event["dispatch_id"]]
            )
            or proof.get("approved")
            or proof.get("accepted")
        ):
            state, reason, terminal = "passed", None, True
        elif "waiting" in proof:
            state, reason = ("waiting_human", None) if proof["waiting"] else MISSING
        elif typ == "started" and node["kind"] != "gate" and event.get("active") is True:
            state, reason = "running", None
        elif typ in {"completed", "finished", "host_returned", "inactive", "lead_decision"}:
            state, reason = MISSING
        elif typ == "planned":
            state, reason = ("pending", None) if state is None else (state, reason)
        else:
            continue
        refs = source_refs
    if not complete:
        state, reason = None, "incomplete_ledger"
    return state, reason, actual_model, refs


def live_receipt(event, run):
    digest = event.get("receipt_sha256")
    if digest is None:
        return {}
    dispatch = event["dispatch_id"]
    if not DIGEST.fullmatch(digest) or not re.fullmatch(r"dispatch-[0-9a-f]{24}", dispatch):
        raise ValueError("invalid live receipt identity")
    event_type = event["event_type"]
    if event_type == "host_returned":
        kind, path = "handoff", f"routing/lead/handoffs/{dispatch}.json"
    elif event_type in {"lead_decision", "approval_requested"}:
        kind = "lead_decision" if event_type == "lead_decision" else "lead_wait"
        path = f"routing/lead/plans/{content_hash(run)}/{dispatch}.json"
    else:
        return {}
    seq = event["seq"]
    return {
        f"lead-receipt-{seq}": {
            "path": path,
            "version": str(seq),
            "sha256": digest,
            "kind": kind,
            "event_seq": seq,
            "node_id": event["node_id"],
            "target_sha256": event["target_sha256"],
            "attempt": event["attempt"],
            "dispatch_id": dispatch,
        }
    }


def run_data(session, state, row, view, params):
    run = row["id"]
    root = state.reads.artifacts.root
    scope = dict(
        workspace_id=session.workspace_id,
        project_id=state.pin.project_id,
        ownership_version=state.pin.ownership_version,
        run_id=run,
    )
    plan_ref, ledger_ref = row["plan"], row["ledger"]
    live = ledger_ref.get("mode") == "append_only"
    if live and (
        row.get("plan_format") != "lead"
        or "freeze" in row
        or "sources" in row
        or ledger_ref != {"mode": "append_only", "version": "1", "path": live_ledger_path(run)}
    ):
        raise ValueError("invalid live ledger registration")
    raw = read_registered(root, plan_ref)
    plan = (
        lead_plan(raw, scope, live=live, co_research_layout=params.get("mode") == "design" and row.get("layout") == "co_research")
        if row.get("plan_format") == "lead" else json.loads(raw)
    )
    if not same_scope(plan, scope):
        raise Fault(404)
    definitions = topology(plan)
    freeze_reason = None
    if "freeze" in row:
        # All three readbacks are independently registered by the binding authority.
        proofs = [
            json.loads(read_registered(root, row["freeze"][k]))
            for k in ("receipt", "approved", "current")
        ]
        proofs[0]["content"] = raw
        if (
            any(proofs[0].get(k) != scope[k] for k in ("project_id", "ownership_version", "run_id"))
            or verify_freeze(*proofs)["state"] != "current"
        ):
            freeze_reason = "freeze_unverified"
    if live:
        # The writer publishes the entire committed watermark through atomic replace.
        # A single bounded open captures that snapshot without creating a read-side lock file.
        ledger_bytes = read_bytes(root, ledger_ref["path"])
        ledger_ref = dict(ledger_ref, sha256=sha256(ledger_bytes).hexdigest())
        ledger = json.loads(ledger_bytes)
        if ledger["first_seq"] != 1:
            raise ValueError("invalid live ledger origin")
    else:
        ledger = json.loads(read_registered(root, ledger_ref))
    ordered, reason = index_events(ledger, scope)
    reason = reason or freeze_reason
    snapshot_basis = [state.pin.revision, row]
    if live:
        snapshot_basis.append(ledger_ref["sha256"])
    snapshot = content_hash(snapshot_basis)
    by_attempt, cards = defaultdict(list), []
    public_pilot = live and any(node.get("public_pilot") for node in definitions.values())
    proposals = {}
    attempts = {}
    for key, node in definitions.items():
        bindings = {}
        for attempt in node.get("attempts", []):
            number = attempt["number"]
            if type(number) is not int or number < 1 or number in bindings:
                raise ValueError("invalid frozen attempt")
            bindings[number] = attempt
        attempts[key] = bindings
    for event in ordered:
        key, number = event.get("node_id"), event.get("attempt")
        node = definitions.get(key)
        attempt = attempts.get(key, {}).get(number)
        if (
            not node
            or not attempt
            or type(number) is not int
            or event.get("target_sha256") != node["target_sha256"]
            or any(event.get(k) != attempt.get(k) for k in LINKS)
        ):
            continue
        registered = live_receipt(event, run) if live else row.get("sources", {})
        proof, refs = receipts(root, registered, event, node, attempt, scope)
        seq = event["seq"]
        typ = event["event_type"]
        proposal = proof.get("proposal_summary")
        verified_candidate = not (public_pilot and typ == "inactive")
        if public_pilot and typ in {"host_returned", "lead_decision", "approval_requested"}:
            if proposal:
                proposals[attempt["dispatch_id"]] = next(
                    ref["sha256"] for ref in refs if ref["source_id"] == "public-proposal"
                )
            verified_candidate = attempt["dispatch_id"] in proposals
            if not verified_candidate:
                proof.pop("accepted", None)
                proof.pop("waiting", None)
        refs = [reference(ledger_ref, "run-events", f"seq:{seq}"), *refs]
        by_attempt[key, number].append((event, proof, refs))
        system = node["execution_kind"] == "deterministic"
        role = "system" if system else node.get("persona") or "human"
        presentation = "role_artifact"
        if system or event["event_type"] in {
            "dispatch_frozen",
            "inactive",
            "lead_decision",
            "planned",
            "started",
        }:
            presentation, role = "system_event", "system"
        elif (role == "intent_clarification" or node["execution_kind"] == "human") and event[
            "event_type"
        ] == "message":
            presentation = "liaison_message"
        cards.append(
            dict(
                id=f"seq-{seq}",
                run_id=run,
                node_id=key,
                seq=seq,
                at=event.get("at"),
                role=role,
                presentation=presentation,
                title="模型回执待对账" if public_pilot and typ == "inactive" else event["title"],
                summary=proposal
                or ("暂无已核实的候选内容" if not verified_candidate else event.get("summary")),
                refs=refs,
                status=(
                    "failed"
                    if event["event_type"] in FAILURES
                    else "partial"
                    if not verified_candidate
                    else "ok"
                ),
            )
        )
    if public_pilot:
        snapshot = content_hash([snapshot, proposals])
    if view == "feed":
        return feed_page(session, scope, run, snapshot, cards, params, reason)
    nodes = []
    for key, node in definitions.items():
        system = node["execution_kind"] == "deterministic"
        conflict = system and any(
            node.get(k) is not None
            for k in (
                "persona",
                "tier",
                "requested_model",
                "actual_model",
                "model",
                "host",
                "effort",
                "reasoning_effort",
                "requested_effort",
                "requested_host",
                "prompt",
                "binding",
            )
        )
        current = max(attempts[key], default=None)
        history = []
        state_value, why, model, refs = None, "uncorrelated", None, []
        when = None
        planned_layout = row.get("layout") == "co_research"
        if planned_layout and not attempts[key] and reason is None:
            state_value, why = "pending", None
        for number in sorted(attempts[key]):
            facts = by_attempt[key, number]
            state_value, why, model, refs = attempt_state(node, facts, reason is None)
            if planned_layout and not facts and reason is None:
                state_value, why = "pending", None
            when = facts[-1][0].get("at") if facts else None
            if number != current:
                history.append(dict(number=number, outcome=state_value or why, at=when, refs=refs))
        checks = {}
        calls = set()
        if current is not None and not reason and not conflict:
            for _, proof, _ in by_attempt[key, current]:
                if "call" in proof:
                    calls.add(proof["call"])
                if "checks" in proof:
                    checks = proof["checks"]
        nodes.append(
            dict(
                id=key,
                scores=linked_case_scores(root, row.get("benchmark_reports", []), calls),
                criteria=[dict(name=k, passed=checks.get(k)) for k in node.get("criteria", [])] if row.get("plan_format") == "lead" else [],
                title=node["title"],
                kind=node["kind"],
                execution_kind=node["execution_kind"],
                persona=None if system else node.get("persona"),
                tier=None if system else node.get("tier"),
                permissions_ref=node.get("permissions_ref"),
                state=None if conflict else state_value,
                reason="field_conflict" if conflict else reason or why,
                attempt=current,
                requested_model=None if system else node.get("requested_model"),
                actual_model=None if system else model,
                observed_at=when,
                refs=refs,
                review_item_id=attempts[key].get(current, {}).get("review_item_id"),
                history=history,
            )
        )
    return dict(
        selected_run_id=run,
        snapshot=snapshot,
        coverage=cover(reason),
        nodes=nodes,
        edges=plan["edges"],
    )


def feed_page(session, scope, run, snapshot, cards, params, reason=None):
    # Bind cursors to binding and filters, and classify source/revision changes as stale.
    cursor_scope = canonical_json(
        ["feed", session.project_binding_id, session.generation, scope, run]
    ).encode()
    start = 0
    if "cursor" in params:
        try:
            version, start = decode_cursor(session, cursor_scope, params["cursor"])
        except Fault:
            raise Fault(409, "STALE_READ") from None
        if version != snapshot or type(start) is not int or not 0 <= start < len(cards):
            raise Fault(409, "STALE_READ")
    end = min(start + 25, len(cards))
    while True:
        cursor = (
            encode_cursor(session, cursor_scope, snapshot, end) if end < len(cards) else None
        )
        feed = dict(
            run_id=run,
            snapshot=snapshot,
            items=cards[start:end],
            next_cursor=cursor,
            coverage=cover(reason),
        )
        if len(canonical_json(feed).encode()) <= JSON_LIMIT or end <= start + 1:
            return public(Feed, feed)
        end -= 1


def assignment_data(session, row, view, params, catalogue):
    from harness.services.lead.workflows import WORKFLOWS

    run = row["task_ref"]
    handoffs = row.get("handoffs", [])
    preferences = row.get("preferences", {})
    runtime = catalogue.get("runtime")
    rsi = catalogue.get("rsi") or {}
    batches = (*WORKFLOWS["research-loop"].stages, ("rsi",))
    if any(event["stage"] == "intent-confirmation" for event in handoffs) or (
        not runtime and not any(event["stage"] == "evidence" for event in handoffs)
    ):
        batches = (batches[0], ("intent-confirmation",), *batches[1:])
    if (row.get("discussion") or {}).get("peer3"):
        batches = tuple((*group, "peer-3") if "peer-2" in group else group for group in batches)
        preferences = {**preferences, "peer-3": row["discussion"]["peer3"]}
    snapshot = content_hash([run, row.get("discussion"), row["label"], handoffs, preferences, runtime, rsi, row.get("skip_review")])
    stages = {
        "lead": ("项目负责人 · 主对话", "理解意图，确定本轮目标与范围"),
        "evidence": ("知识与工具 Agent", "查找项目证据，分发所需工具"),
        "peer-1": ("研究 Agent A", "独立提出方案与验证方法"),
        "peer-3": ("研究 Agent C", "探索新成分并提出可证伪机制"),
        "peer-2": ("研究 Agent B", "独立提出方案与对照条件"),
        "synthesis": ("项目负责人 · 主对话", "汇总提案，说明分歧与取舍"),
        "intent-confirmation": ("意图确认", "等待意图确认"),
        "confirmation": ("方案确认", "等待方案确认"),
        "engineer": ("工程师 Agent", "执行获准的方案，交付工件与验证结果"),
        "review": ("独立核验 Agent", "核对工程结果和证据，指出待修项"),
        "acceptance": ("验收 Agent", "核对验收条件，交付主报告"),
        "rsi": ("RSI 复盘 Agent", "按需复盘，可手动或按周触发"),
    }
    status = {"accepted": "passed", "running": "running", "reconciling": "running", "needs_evidence": None, "rework": None, "stopped": None}
    observed = {stage["id"]: stage for batch in runtime["batches"] for stage in batch} if runtime else {}
    events = {event["stage"]: event for event in handoffs} if not runtime else {}
    nodes, edges, cards = [], [], []

    def references(event):
        artifact = event.get("artifact")
        call = event.get("native_call_id") or event.get("receipt_ref")
        return [dict(source_id=call, version="1", sha256=artifact["sha256"],
                     locator=artifact["ref"])] if call and artifact else []

    for index, batch in enumerate(batches):
        for stage in batch:
            name, activity = stages[stage]
            event = observed.get(stage) or events.get(stage, {})
            phase = event.get("status", "accepted" if stage in events else "pending")
            reason = {"reconciling": "已登记派工，等待或对账回执", "needs_evidence": "等待补证",
                      "rework": "等待返工", "stopped": "已中断，等待处理"}.get(phase)
            reason = event.get("reason") or reason
            if not event and stage in row.get("discussion",{}).get("intents",{}):
                phase,reason="reconciling","已登记派发意图，等待宿主回执"
            if stage == "rsi":
                latest = rsi.get("latest_status")
                phase = {"running": "reconciling", "candidates_ready": "accepted",
                         "no_candidates": "accepted", "no_new_runs": "accepted",
                         "failed": "rework"}.get(latest, "pending")
                reason = "最近一次复盘失败" if latest == "failed" else None
                if rsi.get("scheduled"):
                    activity = "每周复盘" + (" · 下次 " + rsi["next_at"] if rsi.get("next_at") else "")
            synthesis = observed.get("synthesis") or events.get("synthesis", {})
            synthesis_delivered = (synthesis.get("artifact")
                                   and synthesis.get("status", "accepted") == "accepted")
            if stage == "confirmation" and (phase == "skipped" or event.get("mode") == "automatic"):
                activity = "沿用本轮自动执行授权"
            if stage == "confirmation" and (phase == "reconciling" or phase == "pending" and synthesis_delivered):
                phase, reason = "waiting_human", None
            if stage == "review" and phase == "pending" and row.get("skip_review"):
                phase, activity = "skipped", "本轮跳过独立核验"
            if stage == "lead" and phase == "pending":
                activity = "正在澄清意图"
            if stage == "intent-confirmation":
                if phase == "accepted":
                    activity = "已确认 · 自动执行到验收" if event.get("mode") == "automatic" else "已确认意图"
                elif phase == "pending" and events.get("lead", {}).get("artifact"):
                    phase = "waiting_human"
            if stage == "confirmation" and phase == "accepted" and event.get("mode") != "automatic":
                activity = "已确认执行方案"
            if event.get("mode")=="delegated":
                activity="限时授权内代理决策 · 不含计算提交"
            kind = "gate" if stage in {"confirmation", "intent-confirmation"} else "step"
            channel = "human" if kind == "gate" and event.get("mode")!="delegated" else "model"
            configured = preferences.get(stage, {}).get("model")
            if stage in {"lead", "synthesis"}:
                configured = "沿用主对话"
            delivery = event.get("delivery")
            if not delivery and event.get("summary"):
                delivery = "仅有摘要：" + event["summary"]
            if stage == "lead" and stage in events and not event.get("owner"):
                delivery = "此前子 Agent 交接 · " + (delivery or activity)
            nodes.append(dict(id=stage, title=activity, delivery=delivery, kind=kind, execution_kind=channel,
                              persona=name, tier=None, permissions_ref=None,
                              state=status.get(phase, phase), reason=reason, attempt=None,
                              requested_model=event.get("requested_model") or configured,
                              actual_model=event.get("actual_model"), observed_at=event.get("observed_at"),
                              review_item_id=None, refs=references(event), history=[]))
            if index:
                for parent in batches[index - 1]:
                    optional = stage == "rsi"
                    edges.append(dict(to=stage, kind="optional" if optional else "forward",
                                      label="按需复盘" if optional else None, **{"from": parent}))
    edges.append(dict(to="lead", kind="manual_return", label="下一轮回到项目负责人", **{"from": "acceptance"}))
    # Only observed handoffs are activities. Planned topology is shared by every refresh.
    if view == "feed":
        for seq, event in enumerate(handoffs, 1):
            stage = event["stage"]
            if stage not in stages or not event.get("artifact"):
                continue
            cards.append(dict(id=f"handoff-{seq}", run_id=run, node_id=stage, seq=seq, at=event["observed_at"],
                              role=("项目负责人子 Agent" if stage == "lead" and not event.get("owner")
                                    else stages[stage][0]),
                              presentation="liaison_message" if stage in {"confirmation", "intent-confirmation"} else "role_artifact",
                              title="已批准" if stage in {"confirmation", "intent-confirmation"} else "已交付",
                              summary=event["summary"], status="ok", refs=references(event)))
        return feed_page(session, run, run, snapshot, cards, params)
    return dict(selected_run_id=run, snapshot=snapshot, nodes=nodes, edges=edges, coverage=cover())


def projection(session, state, view, params, *, workflow_catalog=None, assignment_row=None):
    if view not in {"graph", "feed", "workflows"}:
        raise Fault(404)
    params=dict(params)
    rid=params.pop("round_id",None) if view!="workflows" else None
    if params.keys() - ({"run_id", "cursor"} if view == "feed" else {"run_id", "mode"}):
        raise Fault(400)
    if params.get("mode") not in {None, "design"}:
        raise Fault(400)
    run = params.get("run_id")
    if (run is None and view == "feed") or (run is not None and not ID.fullmatch(run)):
        raise Fault(400)
    from .queries import effective_scopes

    scopes = effective_scopes(session, state)
    rows = {}
    for row in state.config.get("collaboration_runs", []):
        permissions = set(row.get("required_scopes", ()))
        for source in [*row.get("sources", {}).values(), *row.get("benchmark_reports", [])]:
            permissions.update(source.get("required_scopes", ()))
        if session.workspace_id != row["workspace_id"] or not permissions <= scopes:
            continue
        key = row["id"]
        if not ID.fullmatch(key) or key in rows:
            raise ValueError("invalid run registration")
        rows[key] = row
    active = assignment_row(session, state) if assignment_row else None
    if active:
        if active["id"] in rows:
            raise ValueError("WORKFLOW_ASSIGNMENT_RUN_COLLISION")
        rows = {active["id"]: active, **rows}
        if run is None:
            run = active["id"]
    is_assignment = active is not None and run == active["id"]
    if run is None and len(rows) == 1:
        run = next(iter(rows))
    if run is not None and run not in rows:
        raise Fault(404)
    if view == "workflows":
        from harness.services.lead.workflows import WORKFLOWS

        catalog = {"can_apply": False, "current": None}
        if workflow_catalog is not None and run is not None:
            catalog = workflow_catalog(session, state, rows[run])
        return {
            **catalog,
            "workflows": [WORKFLOWS["research-loop"].model_dump(mode="json")],
        }
    active_catalogue = workflow_catalog(session, state, active) if is_assignment and workflow_catalog else {}
    rounds=active.get("round_rows",[]) if is_assignment else []
    ids=[item["round_id"] for item in rounds]
    if rid and rid not in ids:
        raise Fault(404)
    if rounds:
        rid=rid or ids[-1]
        current=rounds[ids.index(rid)]
        active=dict(active,handoffs=active["load_round"](rid),discussion=current,
                    skip_review=current.get("skip_review",active.get("skip_review")))
        active_catalogue=dict(active_catalogue,runtime=None)
    if view == "feed":
        if is_assignment:
            return assignment_data(session, active, view, params, active_catalogue)
        return run_data(session, state, rows[run], view, params)
    runs = [dict(id=k, label=r["label"], observed_at=r.get("observed_at")) for k, r in rows.items()]
    data = (
        assignment_data(session, active, view, params, active_catalogue) if is_assignment else
        run_data(session, state, rows[run], view, params) if run
        else dict(
            selected_run_id=None,
            snapshot=None,
            nodes=[],
            edges=[],
            coverage=cover() if rows else cover("unbound", "no_source"),
        )
    )
    if rounds:
        from .contracts import PRIVATE
        text=current["evidence"].get("new","历史交接")
        if PRIVATE.search(text):
            text="详见负责人本地记录"
        def describe(r):
            batches=list(dict.fromkeys([*r["batches"],*r.get("linked_batches",[])]))
            label={"open":"进行中","closed":"已结束","legacy":"历史"}[r["state"]]
            if r.get("trial") and r["state"]=="open":
                import time
                if time.time() >= r["trial"]["deadline_epoch"]:
                    label="限时授权已到期"
            return r["round_id"]+" "+label+(" 关联批次 "+", ".join(batches) if batches else "")
        info=" · ".join(describe(r) for r in rounds)
        if current.get("delivery"):
            from harness.services.lead.branch_delivery import delivery_status
            from harness.services.lead.research_branches import project_dir
            artifact = next((e["artifact"] for e in active["handoffs"]
                             if e["stage"]=="acceptance" and e.get("artifact")), None)
            label = "等待验收交稿"
            if artifact:
                try:
                    receipt = delivery_status(project_dir(state.pin),current,artifact)
                    label = {"candidate":"已交稿，待确认写入","reconciling":"写入待对账",
                             "verified":"报告已更新","conflict":"版本冲突，待合并"}.get(receipt["status"], "核对中")
                except (KeyError, ValueError, OSError):
                    label = "报告交付需核对"
            info+=" ｜ 分支 "+current["delivery"]["branch_id"]+" · "+label
        if current["state"]!="legacy":
            info+=" ｜ 共同证据 "+current["evidence_hash"][:12]+" "+text[:500]
        data.update(round_ids=ids,selected_round=rid,discussion_info=info)
    selected = rows.get(run, {})
    return public(Graph, dict(data, runs=runs, roles=[role.value for role in Persona],
                              design_available=is_assignment or selected.get("layout") == "co_research",
                              lead_layout=is_assignment or selected.get("plan_format") == "lead"))
