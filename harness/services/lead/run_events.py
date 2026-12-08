"""Attach a registered event sink to the frozen LeadDriver implementation."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

from filelock import FileLock
from llm_materials.workflow.approval import content_hash

from ..collaboration_events import LeadRunEvents, live_ledger_path
from ..mcp import scoped_path
from .driver import ENGINEER_CONTRACT, LeadDecision, LeadDriver, LeadPlan, LeadTask, _Handoff, _read


class RunEventDriver(LeadDriver):
    def __init__(self, root, host, *, run_events, **options):
        super().__init__(root, host, **options)
        self.run_events = run_events

    def _decide(self, project, task, request, budget, review_path):
        # The native driver has frozen this exact request and is holding lead.lock.
        # Persist the trigger -> dispatch mapping before invoking the original Host.
        self.run_events.record(task, request)
        decision = super()._decide(project, task, request, budget, review_path)
        self._record_return(project, task, request)
        return decision

    def _handoff(self, project, request, host, budget, before_call=None, *, prepared=True):
        if self.run_events.live and request.expected_contract == ENGINEER_CONTRACT:
            original_callback = before_call

            def before_call():
                if original_callback is not None:
                    original_callback()
                task = LeadTask.model_validate_json(request.bounded_prompt)
                self.run_events.record(task, request, started=True)

        return super()._handoff(project, request, host, budget, before_call, prepared=prepared)

    def _record_return(self, project, task, request):
        path = self._handoff_path(project, request.dispatch_id)
        handoff = _read(path, _Handoff)
        if handoff and handoff.request == request and handoff.result is not None:
            digest = sha256(path.read_bytes()).hexdigest() if self.run_events.live else None
            self.run_events.record(task, request, result=handoff.result, receipt_sha=digest)

    def run(self, plan, *, max_calls=None):
        plan = LeadPlan.model_validate_json(plan.model_dump_json())
        self.run_events.require_plan(plan)
        decisions = super().run(plan, max_calls=max_calls)
        # A crashed worker may have persisted a decision before publishing its
        # event. Reconcile only committed native decisions under the native lock.
        directory = self._directory(plan.project_id)
        plan_dir = directory / "plans" / content_hash(plan.plan_id)
        with FileLock(directory / "lead.lock"):
            batches = self.dispatch_plan(plan).batches
            for task, (request,), returned in zip(plan.tasks, batches, decisions, strict=False):
                path = plan_dir / f"{request.dispatch_id}.json"
                decision = _read(path, LeadDecision)
                if decision != returned:
                    # Another caller resumed this decision first. Its own reconciliation
                    # publishes the current revision; this call has no newer observation.
                    continue
                self.ledger.require_frozen_request(plan.project_id, request)
                self.run_events.record(task, request)
                self._record_return(plan.project_id, task, request)
                digest = sha256(path.read_bytes()).hexdigest() if self.run_events.live else None
                self.run_events.record(task, request, decision, receipt_sha=digest)
                if self.run_events.live and task == plan.tasks[-1] and decision.status == "advance":
                    self.run_events.waiting(task, request, decision, digest)
        return decisions


def live_registration(plan, workspace_id):
    """Describe an explicitly bound ledger without changing the workspace pin."""
    if any(
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", label)
        for label in (plan.plan_id, workspace_id, *(task.task_id for task in plan.tasks))
    ):
        raise ValueError("invalid live run identifier")
    frozen = json.dumps(plan.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
    return {
        "id": plan.plan_id,
        "label": "只读科研候选",
        "workspace_id": workspace_id,
        "plan_format": "lead",
        "plan": {
            "path": f"routing/lead/plans/{content_hash(plan.plan_id)}/plan.json",
            "version": "1",
            "sha256": sha256(frozen.encode()).hexdigest(),
        },
        "ledger": {"path": live_ledger_path(plan.plan_id), "version": "1", "mode": "append_only"},
    }


def run_readonly_plan(root, plan, workspace_id, ownership_version, host, *, max_calls):
    """Run an explicit candidate-only plan with an enforced native call budget."""
    if type(max_calls) is not int or not 1 <= len(plan.tasks) <= max_calls <= 3:
        raise ValueError("read-only pilot budget must cover all tasks and be 1–3 calls")
    if plan.public_pilot and (len(plan.tasks) != 1 or max_calls != 1):
        raise ValueError("public literature pilot budget is one call per frozen run")
    if any(not task.read_only or task.allowed_paths or task.co_research for task in plan.tasks):
        raise ValueError("read-only pilot forbids write paths and co-research")
    requests = (request for batch in LeadDriver.dispatch_plan(plan).batches for request in batch)
    if any(
        not request.cannot_approve_or_submit
        or request.execution_scope_ref is not None
        or request.expected_contract != ENGINEER_CONTRACT
        for request in requests
    ):
        raise ValueError("read-only pilot requires engineering candidates without execution scope")
    if type(ownership_version) is not int or ownership_version < 1:
        raise ValueError("invalid project ownership version")
    registration = live_registration(plan, workspace_id)
    root = Path(root).resolve(strict=True)
    project = scoped_path(root / plan.project_id, root).resolve(strict=True)
    path = scoped_path(project / registration["ledger"]["path"], project)
    path.parent.mkdir(parents=True, exist_ok=True)
    events = LeadRunEvents(
        path, workspace_id, plan.project_id, ownership_version, plan.plan_id, live=True
    )
    return RunEventDriver(root, host, run_events=events).run(plan, max_calls=max_calls)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="生成只读候选试跑登记。实际执行需要隔离的无工具模型宿主。",
    )
    parser.add_argument("--describe", action="store_true", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--workspace-id", required=True)
    args = parser.parse_args(argv)
    plan = LeadPlan.model_validate_json(args.plan.read_bytes())
    print(json.dumps(live_registration(plan, args.workspace_id), ensure_ascii=True))


if __name__ == "__main__":
    main()
