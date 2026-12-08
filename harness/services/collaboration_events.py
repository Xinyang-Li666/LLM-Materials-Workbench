"""Producer-side sequence allocation for a registered collaboration run.

The caller supplies its durable trigger ID and its already frozen dispatch IDs.
The event and that list become visible together. Reconciliation uses the returned
IDs on every retry. This module is never invoked by a workbench GET.
"""

from datetime import UTC, datetime
from pathlib import Path

from filelock import FileLock
from llm_materials.workflow.approval import content_hash

from .mcp import atomic_json, read_json


def record_run_event(path: Path, identity: dict, trigger: str, fact: dict, dispatch_ids=()):
    """Append a fact or return the identical first registration under the writer lock."""
    fields = {"workspace_id", "project_id", "ownership_version", "run_id"}
    if identity.keys() != fields or not all(identity.values()) or not trigger:
        raise ValueError("invalid run registration")
    reserved = fields | {"trigger", "seq", "dispatch_ids"}
    if reserved.intersection(fact):
        raise ValueError("event redefines producer fields")
    dispatch_ids = list(dispatch_ids)
    if len(set(dispatch_ids)) != len(dispatch_ids) or not all(
        isinstance(value, str) and value for value in dispatch_ids
    ):
        raise ValueError("invalid dispatch identities")
    payload = dict(identity, **fact, trigger=trigger, dispatch_ids=dispatch_ids)
    with FileLock(str(path) + ".lock"):
        ledger = read_json(path)
        if ledger is None:
            ledger = dict(identity, first_seq=1, last_seq=0, events=[])
        if any(ledger.get(key) != value for key, value in identity.items()):
            raise ValueError("run identity changed")
        events = ledger["events"]
        if ledger["first_seq"] != 1 or ledger["last_seq"] != len(events):
            raise ValueError("incomplete run ledger")
        previous = None
        for seq, event in enumerate(events, 1):
            if event["seq"] != seq:
                raise ValueError("invalid run sequence")
            if event["trigger"] == trigger:
                expected = dict(payload, seq=seq)
                expected.setdefault("at", event["at"])
                if previous or content_hash(event) != content_hash(expected):
                    raise ValueError("trigger replay conflict")
                previous = event
        if previous is not None:
            return previous
        event = dict(payload, seq=len(events) + 1)
        event.setdefault("at", datetime.now(UTC).isoformat())
        events.append(event)
        ledger["last_seq"] = event["seq"]
        atomic_json(path, ledger)
        return event


class LeadRunEvents:
    """Explicitly bind LeadDriver's frozen plan and decisions to one run ledger."""

    def __init__(
        self,
        path: Path,
        workspace_id: str,
        project_id: str,
        ownership_version: int,
        run_id: str,
        *,
        live=False,
    ):
        self.path = path
        self.live = live
        self.identity = dict(
            workspace_id=workspace_id,
            project_id=project_id,
            ownership_version=ownership_version,
            run_id=run_id,
        )

    def require_plan(self, plan):
        if (plan.project_id, plan.plan_id) != (
            self.identity["project_id"],
            self.identity["run_id"],
        ):
            raise ValueError("lead plan does not match run binding")

    def record(self, task, request, decision=None, *, result=None, started=False, receipt_sha=None):
        fact = dict(
            node_id=task.task_id,
            target_sha256=content_hash(task),
            attempt=1,
            dispatch_id=request.dispatch_id,
        )
        if started:
            fact.update(event_type="started", title="工程候选开始生成", active=True)
        elif result is not None:
            fact.update(
                event_type="host_returned",
                title="工程候选已返回",
                output_sha256=content_hash(result.output),
            )
        elif decision is None:
            fact["node_id"] = request.dispatch_id
            fact.update(event_type="dispatch_frozen", title="派工身份已冻结")
        else:
            fact.update(
                event_type="inactive"
                if self.live and decision.status != "advance"
                else "lead_decision",
                title="工程评审已有回执",
                decision_sha256=content_hash(decision),
            )
        if receipt_sha is not None:
            fact["receipt_sha256"] = receipt_sha
        return record_run_event(
            self.path, self.identity, content_hash(fact), fact, [request.dispatch_id]
        )

    def waiting(self, task, request, decision, receipt_sha):
        fact = dict(
            node_id=lead_review_id(self.identity["run_id"]),
            target_sha256=content_hash(task),
            attempt=1,
            dispatch_id=request.dispatch_id,
            event_type="approval_requested",
            title="候选待科研负责人确认",
            decision_sha256=content_hash(decision),
            receipt_sha256=receipt_sha,
        )
        return record_run_event(
            self.path, self.identity, content_hash(fact), fact, [request.dispatch_id]
        )


def lead_review_id(run_id):
    return f"human-{content_hash(run_id)[:24]}"


def live_ledger_path(run_id):
    return f"routing/lead/live/{content_hash(run_id)}/events.json"
