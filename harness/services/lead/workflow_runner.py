"""Advance a frozen workflow through verified, recoverable stage receipts."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from typing import Callable, Literal

from filelock import FileLock
from pydantic import Field
from llm_materials.config.models import ReasoningEffort
from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.routing.co_research_policy import FrozenModelBinding, ProducerIdentity
from llm_materials.routing.dispatch import _atomic_json
from llm_materials.workflow.approval import content_hash

from .driver import HostDispatchError
from .workflow_roles import WorkflowModelSelection
from .workflows import Artifact, Scope, WorkflowStore, bound_workflow


class ResearchIntent(StrictContract):
    """The trusted host resolves this agreement from a verified user approval."""

    scope: Scope
    revision: int = Field(ge=1)
    approval: Artifact
    mode: Literal["co_research", "automatic"]
    objective: NonEmptyStr
    deliverable: NonEmptyStr
    boundaries: NonEmptyStr
    hypothesis: NonEmptyStr | None = None
    falsifier: NonEmptyStr | None = None
    budget: NonEmptyStr | None = None
    stop_conditions: NonEmptyStr | None = None
    max_rounds: int = Field(default=1, ge=1)

    def check(self, scope, revision):
        if (self.scope, self.revision) != (scope, revision):
            raise ValueError("WORKFLOW_INTENT_SCOPE_MISMATCH")
        if self.mode == "automatic" and not all(
            (self.hypothesis, self.falsifier, self.budget, self.stop_conditions)
        ):
            raise ValueError("WORKFLOW_AUTOMATIC_TERMS_REQUIRED")


class StageRequest(StrictContract):
    scope: Scope
    round_id: NonEmptyStr
    stage: NonEmptyStr
    dispatch_id: Sha256Hex
    sources: dict[str, Artifact]
    model: FrozenModelBinding | None
    owner_stage: bool = Field(default=False, exclude_if=lambda value: not value)
    evidence_objective: NonEmptyStr | None = Field(default=None, exclude_if=lambda value: value is None)


class StageReceipt(StrictContract):
    dispatch_id: Sha256Hex
    receipt_ref: NonEmptyStr
    status: Literal["accepted", "needs_evidence", "rework"]
    artifact: Artifact | None = None
    summary: str = ""
    producer: ProducerIdentity | None = None
    actual_effort: ReasoningEffort | None = None
    effort_evidence: Literal["request_only"] | None = Field(default=None, exclude_if=lambda value: value is None)
    native_call_id: NonEmptyStr | None = None


class StageRevision(StrictContract):
    request_id: NonEmptyStr
    blocked_stage: NonEmptyStr
    from_stage: NonEmptyStr
    evidence: dict[NonEmptyStr, Artifact]


class WorkflowRunner:
    """The project owner supplies authorization, native dispatch and receipt verification."""

    def __init__(
        self, store: WorkflowStore, *,
        authorize_dispatch: Callable[[StageRequest], None],
        resolve_model: Callable[[Scope, WorkflowModelSelection, tuple[ProducerIdentity, ...]], FrozenModelBinding],
        dispatch: Callable[[StageRequest], StageReceipt],
        verify_receipt: Callable[[StageRequest, StageReceipt], None],
        authorize_revision: Callable[[Scope, StageRevision, StageReceipt], None] | None = None,
        resolve_intent: Callable[[Scope, int], ResearchIntent | None] | None = None,
        approve_plan: Callable[[StageRequest], StageReceipt | None] | None = None,
        deliver_report: Callable[[Scope, dict, Artifact], None] | None = None,
    ):
        self.store = store
        self.authorize_dispatch = authorize_dispatch
        self.resolve_model = resolve_model
        self.dispatch = dispatch
        self.verify_receipt = verify_receipt
        self.authorize_revision = authorize_revision
        self.resolve_intent = resolve_intent
        self.approve_plan = approve_plan
        self.deliver_report = deliver_report

    def _path(self, scope: Scope, round_id: str):
        base = self.store._path(scope)
        identity = content_hash([scope.model_dump(mode="json"), round_id])
        return base.with_name(f"workflow-round-{identity}.json")

    def snapshot(self, scope: Scope, round_id: str) -> dict | None:
        self.store.authorize(scope)
        path = self._path(scope, round_id)
        if not path.is_file():
            return None
        return self.store._read(path)

    def _save(self, path, state):
        _atomic_json(path, state)

    def _accept(self, state, receipt: StageReceipt) -> None:
        for entry in state["entries"].values():
            if entry["request"]["dispatch_id"] == receipt.dispatch_id:
                break
        else:
            raise ValueError("WORKFLOW_DISPATCH_UNKNOWN")
        request = StageRequest.model_validate_json(self._json(entry["request"]))
        serialized = receipt.model_dump(mode="json")
        if entry["receipt"] is not None:
            if entry["receipt"] != serialized:
                raise ValueError("WORKFLOW_RECEIPT_CONFLICT")
            return
        if receipt.status == "accepted" and receipt.artifact is None:
            raise ValueError("WORKFLOW_STAGE_ARTIFACT_REQUIRED")
        if request.model is not None:
            producer = receipt.producer
            cli = request.model.cli
            if (
                producer is None or receipt.native_call_id is None
                or not cli.matches_effort(receipt.actual_effort, cli.effort, receipt.effort_evidence)
                or (producer.actual_model, producer.actual_host_id, producer.host_identity_sha256)
                != (cli.model, cli.host_id, cli.host_identity_sha256)
                or producer.receipt_ref != receipt.receipt_ref
                or receipt.artifact is not None and producer.artifact_ref != receipt.artifact.ref
            ):
                raise ValueError("WORKFLOW_NATIVE_IDENTITY_MISMATCH")
        if request.owner_stage:
            producer = receipt.producer
            if (producer is None or receipt.native_call_id is None
                    or producer.receipt_ref != receipt.receipt_ref
                    or receipt.artifact is not None and producer.artifact_ref != receipt.artifact.ref):
                raise ValueError("WORKFLOW_NATIVE_IDENTITY_MISMATCH")
        if request.model is not None or request.owner_stage:
            prior_entries = [*state["entries"].values()]
            for revision in state.get("revisions", []):
                prior_entries.extend(revision["superseded"].values())
            if any(
                other["receipt"] and other["receipt"]["native_call_id"] == receipt.native_call_id
                for other in prior_entries
            ):
                raise ValueError("WORKFLOW_NATIVE_CALL_REUSED")
        if request.model is not None:
            request.model.require_independent(
                producer.actual_model, producer.actual_host_id, producer.host_identity_sha256,
            )
        self.verify_receipt(request, receipt)
        entry["receipt"] = serialized
        entry["received_at"] = datetime.now(UTC).isoformat()

    @staticmethod
    def _json(value):
        from json import dumps

        return dumps(value)

    def reconcile(self, scope: Scope, round_id: str, receipt: StageReceipt) -> dict:
        self.store.authorize(scope)
        path = self._path(scope, round_id)
        with FileLock(str(path) + ".lock"):
            self.store.authorize(scope)
            if not path.is_file():
                raise ValueError("WORKFLOW_ROUND_UNKNOWN")
            state = self.store._read(path)
            self._accept(state, receipt)
            self._save(path, state)
            return state

    def revise(self, scope: Scope, round_id: str, change: StageRevision) -> dict:
        self.store.authorize(scope)
        path = self._path(scope, round_id)
        with FileLock(str(path) + ".lock"):
            self.store.authorize(scope)
            state = self.store._read(path)
            if "entries" not in state:
                raise ValueError("WORKFLOW_ROUND_UNKNOWN")
            revisions = state.setdefault("revisions", [])
            command = change.model_dump(mode="json")
            for revision in revisions:
                if revision["command"]["request_id"] == change.request_id:
                    if revision["command"] != command:
                        raise ValueError("WORKFLOW_REVISION_REPLAY_CONFLICT")
                    return state
            if not any(
                record["round_id"] == round_id and record["state"] == "open"
                for record in self.store.list_rounds(scope)
            ):
                raise ValueError("WORKFLOW_ROUND_NOT_OPEN")
            entries = state["entries"]
            if any(entry["receipt"] is None for entry in entries.values()):
                raise ValueError("WORKFLOW_STAGE_IN_FLIGHT")
            blocked = entries.get(change.blocked_stage, {}).get("receipt")
            if not blocked or blocked["status"] == "accepted":
                raise ValueError("WORKFLOW_STAGE_NOT_BLOCKED")
            workflow = bound_workflow(state)
            stages = [stage for batch in workflow.stages for stage in batch]
            expected_target = (
                "engineer" if blocked["status"] == "rework" and change.blocked_stage == "review"
                else "evidence" if blocked["status"] == "needs_evidence" and
                stages.index(change.blocked_stage) >= stages.index("evidence")
                else change.blocked_stage
            )
            if change.from_stage != expected_target:
                raise ValueError("WORKFLOW_REVISION_WRONG_STAGE")
            if not change.evidence or self.authorize_revision is None:
                raise ValueError("WORKFLOW_REVISION_AUTHORIZATION_REQUIRED")
            self.authorize_revision(scope, change, StageReceipt.model_validate_json(self._json(blocked)))
            affected = False
            superseded = {}
            for batch in workflow.stages:
                affected = affected or change.from_stage in batch
                if affected:
                    for stage in batch:
                        if stage in entries:
                            superseded[stage] = entries.pop(stage)
            revisions.append({"command": command, "superseded": superseded})
            self._save(path, state)
            return state

    def _request(self, scope, round_id, revision, binding, stage, sources, entries, intent=None):
        seat = "lead" if stage == "synthesis" else stage
        model = None
        workflow = bound_workflow(binding)
        if seat in workflow.model_seats:
            selected = WorkflowModelSelection.model_validate_json(self._json(binding["routes"][seat]))
            authors = ()
            if stage == "review":
                raw = entries["engineer"]["receipt"]["producer"]
                authors = (ProducerIdentity.model_validate(raw),)
            model = self.resolve_model(scope, selected, authors)
            if (model.cli, model.delegation, model.policy_hash, model.reviewed) != (
                selected.cli, selected.delegation, selected.policy_hash, authors,
            ):
                raise ValueError("WORKFLOW_FROZEN_MODEL_CHANGED")
        dispatch_id = content_hash([
            scope.model_dump(mode="json"), round_id, revision, stage,
            {key: artifact.model_dump(mode="json") for key, artifact in sources.items()},
        ])
        return StageRequest(scope=scope, round_id=round_id, stage=stage, dispatch_id=dispatch_id,
                            sources=sources, model=model, owner_stage=stage in workflow.owner_stages,
                            evidence_objective=intent.objective if intent and stage == "evidence" else None)

    def _intent(self, scope, revision, workflow):
        if workflow.id != "research-loop" or workflow.version < 3:
            return None
        intent = self.resolve_intent(scope, revision) if self.resolve_intent else None
        if intent is None:
            raise ValueError("WORKFLOW_INTENT_CONFIRMATION_REQUIRED")
        intent.check(scope, revision)
        return intent

    @staticmethod
    def _automatic_id(intent, number):
        return "automatic-" + content_hash([intent.approval.sha256, number])[:32]

    def run_automatically(self, scope, revision, *, should_continue):
        """Resume a deterministic series inside the agreement's round limit."""
        binding = self.store.current(scope)
        if not binding or binding["revision"] != revision:
            raise ValueError("WORKFLOW_REVISION_CHANGED")
        intent = self._intent(scope, revision, bound_workflow(binding))
        if intent is None or intent.mode != "automatic":
            raise ValueError("WORKFLOW_AUTOMATIC_INTENT_REQUIRED")
        round_id = None
        results = []
        for number in range(1, intent.max_rounds + 1):
            parent = round_id
            round_id = self._automatic_id(intent, number)
            result = self.run(scope, round_id, revision, parent, _automatic_number=number)
            results.append(result)
            if result["state"] != "closed" or not should_continue(intent, result):
                break
        return results

    def run(self, scope: Scope, round_id: str, revision: int, parent_round: str | None = None,
            *, _automatic_number: int | None = None) -> dict:
        self.store.authorize(scope)
        path = self._path(scope, round_id)
        with FileLock(str(path) + ".lock"):
            binding = self.store.current(scope)
            if binding is None:
                raise ValueError("WORKFLOW_REVISION_CHANGED")
            if binding["revision"] == revision:
                intent = self._intent(scope, revision, bound_workflow(binding))
                if intent and intent.mode == "automatic" and (
                    _automatic_number is None or not 1 <= _automatic_number <= intent.max_rounds
                    or round_id != self._automatic_id(intent, _automatic_number)
                    or parent_round != (None if _automatic_number == 1
                                        else self._automatic_id(intent, _automatic_number - 1))
                ):
                    raise ValueError("WORKFLOW_AUTOMATIC_SERIES_REQUIRED")
            else:
                existing = next((r for r in self.store.list_rounds(scope) if r["round_id"] == round_id), None)
                if not existing or existing["state"] != "closed":
                    raise ValueError("WORKFLOW_REVISION_CHANGED")
                intent = None
            record = self.store.open_round(scope, round_id, revision, parent_round)
            if record["state"] == "closed":
                state = self.store._read(path)
                if not state.get("entries"):
                    raise ValueError("WORKFLOW_CLOSED_ROUND_RECEIPTS_MISSING")
                if state["state"] != "closed":
                    state.update(state="closed", deliverable=record["deliverable"])
                    self._save(path, state)
                return state
            binding = self.store.current(scope)
            if binding is None or binding["revision"] != revision:
                raise ValueError("WORKFLOW_REVISION_CHANGED")
            workflow = bound_workflow(binding)
            state = self.store._read(path) if path.exists() else {
                "workflow_id": workflow.id, "workflow_version": workflow.version, "round_id": round_id, "revision": revision,
                "state": "open", "entries": {},
            }
            if intent:
                digest = content_hash(intent.model_dump(mode="json"))
                if state.setdefault("intent_sha256", digest) != digest:
                    raise ValueError("WORKFLOW_INTENT_CHANGED")
                state["intent_mode"] = intent.mode
            entries = state["entries"]
            sources = {"prior-round": Artifact.model_validate(record["input"])} if record["input"] else {}
            if "delivery" in record:
                target = record["delivery"]
                sources["research-branch"] = Artifact(ref="branch:" + target["branch_id"],
                                                       sha256=target["target_digest"])
            if intent:
                sources["confirmed-intent"] = intent.approval
            for index, revision_record in enumerate(state.get("revisions", []), 1):
                for key, artifact in revision_record["command"]["evidence"].items():
                    sources[f"supplement:{index}:{key}"] = Artifact.model_validate(artifact)
            for batch in workflow.stages:
                if intent and batch == ("confirmation",):
                    if intent.mode == "automatic":
                        continue
                    if "confirmation" not in entries:
                        request = self._request(scope, round_id, revision, binding, "confirmation", sources, entries)
                        approved = self.approve_plan(request) if self.approve_plan else None
                        if approved is None:
                            state["waiting_for"] = "plan_confirmation"
                            self._save(path, state)
                            return state
                        if approved.dispatch_id != request.dispatch_id or approved.status != "accepted":
                            raise ValueError("WORKFLOW_PLAN_APPROVAL_MISMATCH")
                        entries["confirmation"] = {"request": request.model_dump(mode="json"), "receipt": None}
                        self._accept(state, approved)
                        state.pop("waiting_for", None)
                        self._save(path, state)
                if any(stage in entries and entries[stage]["receipt"] is None for stage in batch):
                    return state
                pending = [stage for stage in batch if stage not in entries]
                requests = [
                    self._request(scope, round_id, revision, binding, stage, sources, entries, intent)
                    for stage in pending
                ]
                for request in requests:
                    self.authorize_dispatch(request)
                for request in requests:
                    entries[request.stage] = {
                        "request": request.model_dump(mode="json"), "receipt": None,
                        "started_at": datetime.now(UTC).isoformat(),
                    }
                if requests:
                    self._save(path, state)
                    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
                        jobs = {pool.submit(self.dispatch, request): request for request in requests}
                        for job in as_completed(jobs):
                            request = jobs[job]
                            try:
                                receipt = job.result()
                            except HostDispatchError:
                                continue
                            if receipt.dispatch_id != request.dispatch_id:
                                raise ValueError("WORKFLOW_RECEIPT_LINK_MISMATCH")
                            self._accept(state, receipt)
                            self._save(path, state)
                for stage in batch:
                    receipt = entries[stage]["receipt"]
                    if not receipt or receipt["status"] != "accepted":
                        return state
                    sources[stage] = Artifact.model_validate(receipt["artifact"])
            deliverable = sources[workflow.stages[-1][-1]]
            if "delivery" in record:
                from .branch_delivery import delivery_status
                item = dict(**record,**scope.model_dump(mode="json"))
                project = self.store.root / scope.project_id
                status = delivery_status(project,item,deliverable.model_dump(mode="json"))
                if status["status"] != "verified":
                    if self.deliver_report is None:
                        state["waiting_for"] = "report_delivery"
                        self._save(path,state)
                        return state
                    self.deliver_report(scope,item,deliverable)
                state.pop("waiting_for",None)
            self.store.close_round(scope, round_id, deliverable)
            state["state"] = "closed"
            state["deliverable"] = deliverable.model_dump(mode="json")
            self._save(path, state)
            return state

