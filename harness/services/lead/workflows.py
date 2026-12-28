"""Versioned collaboration bindings and rounds, separate from the workbench read model."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Callable, Literal

from filelock import FileLock
from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.routing.dispatch import _atomic_json
from llm_materials.workflow.approval import content_hash
from pydantic import Field


class Workflow(StrictContract):
    id: str
    label: str
    version: int = 1
    stages: tuple[tuple[str, ...], ...]
    model_seats: tuple[str, ...]
    owner_stages: tuple[str, ...] = ()
    deliverable: Literal["discussion", "report"]


_V1_WORKFLOWS = {
    item.id: item for item in (
        Workflow(id="dual-research", label="双 Agent 共研工作流", deliverable="discussion",
                 stages=(("lead",), ("evidence",), ("peer-1", "peer-2"), ("synthesis",)),
                 model_seats=("lead", "evidence", "peer-1", "peer-2")),
        Workflow(id="research-loop", label="科研闭环工作流", deliverable="report",
                 stages=(("lead",), ("evidence",), ("confirmation",), ("engineer",),
                         ("review",), ("acceptance",)),
                 model_seats=("lead", "evidence", "engineer", "review", "acceptance")),
    )
}


_research_loop_v2 = Workflow(
    id="research-loop", label=_V1_WORKFLOWS["research-loop"].label, version=2,
    deliverable="report",
    stages=(("lead",), ("evidence",), ("peer-1", "peer-2"), ("synthesis",),
            ("confirmation",), ("engineer",), ("review",), ("acceptance",)),
    model_seats=("lead", "evidence", "peer-1", "peer-2", "engineer", "review", "acceptance"),
)
_research_loop_v3 = _research_loop_v2.model_copy(update={
    "version": 3,
    "owner_stages": ("lead", "synthesis"),
    "model_seats": tuple(seat for seat in _research_loop_v2.model_seats if seat != "lead"),
})
WORKFLOWS = {**_V1_WORKFLOWS, "research-loop": _research_loop_v3}
_WORKFLOW_VERSIONS = {(item.id, item.version): item for item in
                      (*_V1_WORKFLOWS.values(), _research_loop_v2, _research_loop_v3)}


def bound_workflow(record: dict) -> Workflow:
    version = record.get("workflow_version", 1)
    definition = _WORKFLOW_VERSIONS.get((record["workflow_id"], version))
    if definition is None or definition.version != version:
        raise ValueError("WORKFLOW_TEMPLATE_UNAVAILABLE")
    return definition


class Scope(StrictContract):
    project_id: NonEmptyStr = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    ownership_version: int = Field(ge=1)
    task_ref: NonEmptyStr


class Switch(StrictContract):
    request_id: NonEmptyStr
    expected_revision: int = Field(ge=0)
    workflow_id: str
    workflow_version: int
    policy_hash: Sha256Hex
    models: dict[str, NonEmptyStr]


class Artifact(StrictContract):
    ref: NonEmptyStr
    sha256: Sha256Hex


class WorkflowStore:
    """Share LeadDriver's project lock. Callbacks must be trusted, read-only checks."""

    def __init__(
        self,
        root: Path,
        *,
        authorize: Callable[[Scope], None],
        require_idle: Callable[[Scope], None],
        validate_models: Callable[[Scope, Workflow, Switch], dict],
        verify_closure: Callable[[Scope, Workflow, dict, Artifact], None],
    ):
        self.root = root.resolve()
        self.authorize = authorize
        self.require_idle = require_idle
        self.validate_models = validate_models
        self.verify_closure = verify_closure

    def _path(self, scope: Scope) -> Path:
        directory = (self.root / scope.project_id / "routing" / "lead").resolve()
        if not directory.is_relative_to(self.root):
            raise ValueError("WORKFLOW_SCOPE_ESCAPE")
        return directory / ("workflow-" + content_hash(scope.model_dump(mode="json")) + ".json")

    @staticmethod
    def _read(path: Path) -> dict:
        import json

        if not path.exists():
            return {"bindings": [], "rounds": {}}
        return json.loads(path.read_text(encoding="utf-8"))

    def current(self, scope: Scope) -> dict | None:
        self.authorize(scope)
        bindings = self._read(self._path(scope))["bindings"]
        return bindings[-1] if bindings else None

    def list_rounds(self, scope: Scope) -> tuple[dict, ...]:
        self.authorize(scope)
        rounds = self._read(self._path(scope))["rounds"].values()
        return tuple(sorted(rounds, key=lambda row: row.get("opened_at", row.get("closed_at", ""))))

    def apply(self, scope: Scope, change: Switch, *, validate_models=None) -> dict:
        change = Switch.model_validate_json(change.model_dump_json())
        path = self._path(scope)
        self.authorize(scope)
        path.parent.mkdir(parents=True, exist_ok=True)
        body = change.model_dump(mode="json")
        with FileLock(path.parent / "lead.lock"):
            self.authorize(scope)
            state = self._read(path)
            bindings = state["bindings"]
            for binding in bindings:
                if binding["request_id"] == change.request_id:
                    if binding["command_hash"] != content_hash(body):
                        raise ValueError("WORKFLOW_REPLAY_CONFLICT")
                    return binding
            if change.expected_revision != len(bindings):
                raise ValueError("WORKFLOW_REVISION_CHANGED")
            if any(round_["state"] == "open" for round_ in state["rounds"].values()):
                raise ValueError("WORKFLOW_ROUND_IN_FLIGHT")
            self.require_idle(scope)
            definition = WORKFLOWS.get(change.workflow_id)
            if definition is None or definition.version != change.workflow_version:
                raise ValueError("WORKFLOW_TEMPLATE_UNAVAILABLE")
            if change.models.keys() != set(definition.model_seats):
                raise ValueError("WORKFLOW_MODEL_SEATS_MISMATCH")
            validate = validate_models or self.validate_models
            models = validate(scope, definition, change)
            binding = dict(body, revision=len(bindings) + 1, routes=models,
                           command_hash=content_hash(body), scope=scope.model_dump(mode="json"))
            bindings.append(binding)
            _atomic_json(path, state)
            return binding

    def open_round(self, scope: Scope, round_id: str, revision: int,
                   parent_round: str | None = None) -> dict:
        if not round_id:
            raise ValueError("WORKFLOW_ROUND_ID_REQUIRED")
        path = self._path(scope)
        self.authorize(scope)
        with FileLock(path.parent / "lead.lock"):
            self.authorize(scope)
            state = self._read(path)
            rounds, bindings = state["rounds"], state["bindings"]
            previous = rounds.get(round_id)
            if previous:
                if (previous["binding_revision"], previous["parent_round"]) != (revision, parent_round):
                    raise ValueError("WORKFLOW_ROUND_REPLAY_CONFLICT")
                return previous
            if not bindings or bindings[-1]["revision"] != revision:
                raise ValueError("WORKFLOW_REVISION_CHANGED")
            if any(r["state"] == "open" for r in rounds.values()):
                raise ValueError("WORKFLOW_ROUND_IN_FLIGHT")
            self.require_idle(scope)
            parent = rounds.get(parent_round)
            if parent_round is not None and (not parent or parent["state"] != "closed"):
                raise ValueError("WORKFLOW_PARENT_NOT_CLOSED")
            record = dict(round_id=round_id, binding_revision=revision, state="open",
                          parent_round=parent_round, input=parent["deliverable"] if parent else None,
                          opened_at=datetime.now(UTC).isoformat())
            if bound_workflow(bindings[-1]).deliverable == "report":
                from .branch_delivery import freeze
                info = dict(**record, **scope.model_dump(mode="json"))
                freeze(self.root/scope.project_id,info)
                if "delivery" in info:
                    record["delivery"] = info["delivery"]
            rounds[round_id] = record
            _atomic_json(path, state)
            return record

    def close_round(self, scope: Scope, round_id: str, deliverable: Artifact) -> dict:
        path = self._path(scope)
        self.authorize(scope)
        with FileLock(path.parent / "lead.lock"):
            self.authorize(scope)
            state = self._read(path)
            record = state["rounds"].get(round_id)
            if record is None:
                raise ValueError("WORKFLOW_ROUND_UNKNOWN")
            output = deliverable.model_dump(mode="json")
            if record["state"] == "closed":
                if record["deliverable"] != output:
                    raise ValueError("WORKFLOW_CLOSE_REPLAY_CONFLICT")
                return record
            binding = state["bindings"][record["binding_revision"] - 1]
            self.verify_closure(scope, bound_workflow(binding), record, deliverable)
            if bound_workflow(binding).deliverable == "report":
                from .branch_delivery import require_verified_delivery
                info = dict(**record, **scope.model_dump(mode="json"))
                receipt = require_verified_delivery(self.root/scope.project_id,info,output)
                if receipt:
                    record["delivery_ref"] = receipt["delivery_ref"]
            record.update(state="closed", deliverable=output, closed_at=datetime.now(UTC).isoformat())
            _atomic_json(path, state)
            return record

