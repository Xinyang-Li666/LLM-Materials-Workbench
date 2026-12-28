"""Transport adapter for the authorized workspace owner.

The owner supplies the live grant and deployment catalog for a registered run.
A historical plan or an ordinary read-only session never supplies that grant.
"""

import json
import re
from pathlib import Path
from dataclasses import dataclass
from typing import Callable

from .workflow_roles import WorkflowRoleCatalog, delegation_for
from .workflows import Scope, Switch, WORKFLOWS, WorkflowStore, bound_workflow


def project_model_preferences(pin):
    if not hasattr(pin, "state_root"):
        return {}
    from harness.services.mcp import scoped_path
    from llm_materials.storage.layout import StorageLayout
    root = Path(pin.state_root)
    directory = StorageLayout(root).project_dir(pin.project_id)
    path = scoped_path(directory / "routing" / "workflow-model-preferences.json", root)
    if not path.exists():
        return {}
    value = json.loads(path.read_text("utf-8"))
    if (value["project_id"], value["ownership_version"]) != (pin.project_id, pin.ownership_version):
        return {}
    return value["seats"]


def assignment_model_preferences(pin, task_ref):
    defaults = project_model_preferences(pin)
    if not hasattr(pin, "state_root") or not re.fullmatch(r"workflow-task-[a-f0-9]+", task_ref):
        return defaults

    from harness.services.mcp import scoped_path
    from llm_materials.storage.layout import StorageLayout

    root = Path(pin.state_root)
    directory = StorageLayout(root).project_dir(pin.project_id)
    path = scoped_path(directory / "routing" / "assignments" / (task_ref + ".preferences.json"), root)
    if not path.exists():
        return defaults
    value = json.loads(path.read_text("utf-8"))
    expected = Scope(project_id=pin.project_id, ownership_version=pin.ownership_version, task_ref=task_ref)
    if value["scope"] != expected.model_dump(mode="json"):
        raise ValueError("WORKFLOW_PREFERENCES_SCOPE_MISMATCH")
    seats = value["seats"]
    if not isinstance(seats, dict) or not all(
        seat in WORKFLOWS["research-loop"].model_seats and isinstance(choice, dict)
        and {"channel", "model", "effort"} <= choice.keys() <= {"channel", "model", "effort", "endpoint"}
        and all(isinstance(field, str) and field for field in choice.values())
        for seat, choice in seats.items()
    ):
        raise ValueError("WORKFLOW_PREFERENCES_INVALID")
    return {**defaults, **seats}


@dataclass(frozen=True)
class WorkflowAccess:
    scope: Scope
    permissions_ref: str
    models: WorkflowRoleCatalog


class WorkflowControl:
    def __init__(
        self, store: WorkflowStore, access: Callable[..., WorkflowAccess | None],
        *, round_reader: Callable[[Scope, str], dict | None] | None = None,
        rsi_status: Callable[[Scope], dict] | None = None,
    ):
        self.store = store
        self.access = access
        self.round_reader = round_reader
        self.rsi_status = rsi_status

    def _resolve(self, session, state, row) -> WorkflowAccess | None:
        access = self.access(session, state, row)
        if access and (
            access.scope.project_id != session.project_id
            or access.scope.ownership_version != session.grant.ownership_version
            or access.scope.task_ref != row.get("task_ref")
        ):
            raise ValueError("WORKFLOW_BINDING_CHANGED")
        return access

    @staticmethod
    def seats(access: WorkflowAccess, workflow_id: str):
        return {
            seat: delegation_for(seat, access.permissions_ref)
            for seat in WORKFLOWS[workflow_id].model_seats
        }

    @staticmethod
    def public(binding):
        if binding is None:
            return None
        return {
            **{key: binding[key] for key in ("workflow_id", "workflow_version", "revision")},
            "models": {
                seat: route["cli"]["model"] for seat, route in binding["routes"].items()
            },
        }

    def catalog(self, session, state, row):
        access = self._resolve(session, state, row)
        if access is None:
            return {"can_apply": False, "current": None}
        current = self.store.current(access.scope)
        workflow_id = "research-loop"
        seats = self.seats(access, workflow_id)
        preview = access.models.preview(seats)
        defaults = self._default_routes(access, state, seats, preview, current)
        for seat in preview["seats"]:
            seat["recommended_route_id"] = defaults[seat["seat"]]
        try:
            access.models.freeze(seats, defaults, preview["revision"])
            can_apply = True
        except ValueError:
            can_apply = False
        return {
            "can_apply": can_apply,
            "current": self.public(current),
            "task_ref": access.scope.task_ref,
            "model_catalog": {workflow_id: preview},
            "runtime": self.runtime(access.scope, current),
            "rsi": self._rsi(access.scope),
        }

    def _rsi(self, scope):
        if self.rsi_status is None:
            return None
        state = self.rsi_status(scope)
        latest = state.get("latest") or {}
        return {
            "scheduled": state.get("schedule") is not None,
            "next_at": state.get("next_at"),
            "latest_status": latest.get("state"),
        }

    def runtime(self, scope, binding):
        if binding is None or self.round_reader is None:
            return None
        rounds = self.store.list_rounds(scope)
        if not rounds:
            return None
        active = rounds[-1]
        snapshot = self.round_reader(scope, active["round_id"])
        if snapshot is None:
            return None
        definition = bound_workflow(snapshot)
        records = []
        for batch in definition.stages:
            stages = []
            for stage in batch:
                entry = snapshot["entries"].get(stage, {})
                receipt = entry.get("receipt")
                request = entry.get("request", {})
                model = request.get("model")
                producer = receipt.get("producer") if receipt else None
                stages.append({
                    "id": stage,
                    "status": (
                        receipt["status"] if receipt else "reconciling" if entry else
                        "waiting_human" if stage == "confirmation" and snapshot.get("waiting_for") == "plan_confirmation" else
                        "skipped" if stage == "confirmation" and snapshot.get("intent_mode") == "automatic" else
                        "pending"
                    ),
                    "requested_model": model["cli"]["model"] if model else None,
                    "actual_model": producer["actual_model"] if producer else None,
                    "requested_effort": model["cli"]["effort"] if model else None,
                    "actual_effort": receipt.get("actual_effort") if receipt else None,
                    "effort_evidence": receipt.get("effort_evidence") if receipt else None,
                    "summary": receipt["summary"] if receipt else None,
                    "artifact": receipt["artifact"] if receipt else None,
                    "receipt_ref": receipt["receipt_ref"] if receipt else None,
                    "native_call_id": receipt["native_call_id"] if receipt else None,
                    "observed_at": entry.get("received_at") or entry.get("started_at"),
                })
            records.append(stages)
        return {
            "round_id": active["round_id"], "workflow": definition.label,
            "state": active["state"], "batches": records,
        }

    @staticmethod
    def _default_routes(access, state, seats, preview, current):
        defaults = {seat["seat"]: seat["recommended_route_id"] for seat in preview["seats"]}
        prior = current["models"] if current else {}
        available = {
            seat["seat"]: {route["route_id"] for route in seat["routes"]}
            for seat in preview["seats"]
        }
        preferred = {
            seat: prior[seat] if prior.get(seat) in available[seat] else route
            for seat, route in defaults.items()
        }
        if preferred != defaults and all(preferred.values()):
            try:
                access.models.freeze(seats, preferred, preview["revision"])
                defaults = preferred
            except ValueError:
                pass
        preferences = assignment_model_preferences(state.pin, access.scope.task_ref) if state and hasattr(state, "pin") else {}
        for seat in preview["seats"]:
            choice = preferences.get(seat["seat"])
            if choice:
                defaults[seat["seat"]] = next((route["route_id"] for route in seat["routes"]
                    if route["model"] == choice["model"] and route["effort"] == choice["effort"]
                    and all(key not in choice or route[key] == choice[key]
                            for key in ("channel", "endpoint"))), None)
        return defaults

    def draft_switch(self, session, state, row, workflow_id: str, request_id: str) -> dict:
        """Build a chat confirmation from the same catalogue used for apply."""
        access = self._resolve(session, state, row)
        if access is None:
            raise ValueError("WORKFLOW_NOT_AUTHORIZED")
        definition = WORKFLOWS.get(workflow_id)
        if definition is None:
            raise ValueError("WORKFLOW_TEMPLATE_UNAVAILABLE")
        current = self.store.current(access.scope)
        seats = self.seats(access, workflow_id)
        preview = access.models.preview(seats)
        defaults = self._default_routes(access, state, seats, preview, current)
        return {
            "scope": access.scope.model_dump(mode="json"),
            "task_ref": access.scope.task_ref,
            "workflow": definition.label,
            "seats": preview["seats"],
            "command": {
                "request_id": request_id, "expected_revision": current["revision"] if current else 0,
                "workflow_id": workflow_id, "workflow_version": definition.version,
                "policy_hash": preview["revision"], "models": defaults,
            },
        }

    def confirm_switch(self, session, state, row, draft: dict, changes: dict[str, str]) -> dict:
        """Apply the user's confirmed draft through the normal revision and policy checks."""
        access = self._resolve(session, state, row)
        if access is None or draft.get("scope") != access.scope.model_dump(mode="json"):
            raise ValueError("WORKFLOW_BINDING_CHANGED")
        command = draft["command"]
        if not changes.keys() <= command["models"].keys():
            raise ValueError("WORKFLOW_MODEL_SEATS_MISMATCH")
        return self.apply(session, state, row, Switch.model_validate({
            **command, "models": command["models"] | changes,
        }))

    def apply(self, session, state, row, command: Switch):
        access = self._resolve(session, state, row)
        if access is None:
            raise ValueError("WORKFLOW_NOT_AUTHORIZED")
        return self.public(self.store.apply(
            access.scope,
            command,
            validate_models=lambda scope, definition, switch: {
                seat: selection.model_dump(mode="json")
                for seat, selection in access.models.freeze(
                    self.seats(access, definition.id), switch.models, switch.policy_hash,
                ).items()
            },
        ))

