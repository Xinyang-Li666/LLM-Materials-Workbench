"""Idempotent unified research orchestration until the next safe pause."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from pydantic import Field, JsonValue, model_validator

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.storage.layout import StorageLayout
from llm_materials.storage.locking import project_lock

from .approval import content_hash
from .events import EventType, make_event
from .ports import StepStatus, WorkflowStepResult
from .service import WorkflowService
from .states import ProjectState, WorkflowPhase
from .views import OrchestrationResult, PauseCode, PendingApproval


class CapabilityUnavailable(RuntimeError):
    code = "CAPABILITY_UNAVAILABLE"


class BudgetExhausted(RuntimeError):
    pass


class StepValidationError(RuntimeError):
    pass


class ScientificConflict(RuntimeError):
    pass


class ActionPhase(StrEnum):
    INTENT = "intent"
    COMPLETED = "completed"


class ActionRecord(StrictContract):
    action_id: NonEmptyStr
    phase: ActionPhase = ActionPhase.COMPLETED
    input_hash: Sha256Hex
    expected_revision: int = Field(ge=0)
    output_refs: tuple[NonEmptyStr, ...] = ()
    result: WorkflowStepResult | None = None
    recovery_ref: NonEmptyStr | None = None

    @model_validator(mode="after")
    def validate_phase(self) -> ActionRecord:
        if self.phase is ActionPhase.INTENT and self.result is not None:
            raise ValueError("action intent cannot contain a result")
        if self.phase is ActionPhase.COMPLETED and self.result is None:
            raise ValueError("completed action requires a result")
        return self


class ActionLedger:
    def __init__(
        self,
        layout: StorageLayout,
        *,
        replacer: Callable[[Path, Path], None] = os.replace,
    ) -> None:
        self._layout = layout
        self._replace = replacer

    def get(self, project_id: str, action_id: str) -> ActionRecord | None:
        path = self._path(project_id, action_id)
        if not path.exists():
            return None
        return ActionRecord.model_validate_json(path.read_text(encoding="utf-8"))

    def record(
        self,
        project_id: str,
        action_id: str,
        inputs: dict[str, JsonValue],
        expected_revision: int,
        result: WorkflowStepResult,
    ) -> ActionRecord:
        intent = self.begin(project_id, action_id, "legacy", inputs, expected_revision)
        if intent.phase is ActionPhase.COMPLETED:
            return intent
        return self.complete(project_id, intent, result)

    def begin(
        self,
        project_id: str,
        action_id: str,
        _phase: str,
        inputs: dict[str, JsonValue],
        expected_revision: int,
        *,
        recovery_ref: str | None = None,
    ) -> ActionRecord:
        digest = content_hash(inputs)
        with project_lock(self._layout.project_dir(project_id)):
            existing = self.get(project_id, action_id)
            if existing is not None:
                if (
                    existing.input_hash != digest
                    or existing.expected_revision != expected_revision
                ):
                    raise ScientificConflict(
                        "action_id was reused with different inputs or expected revision"
                    )
                return existing
            record = ActionRecord(
                action_id=action_id,
                phase=ActionPhase.INTENT,
                input_hash=digest,
                expected_revision=expected_revision,
                recovery_ref=recovery_ref,
            )
            self._write(project_id, record)
            return record

    def complete(
        self,
        project_id: str,
        intent: ActionRecord,
        result: WorkflowStepResult,
    ) -> ActionRecord:
        with project_lock(self._layout.project_dir(project_id)):
            current = self.get(project_id, intent.action_id)
            if current is None or current.input_hash != intent.input_hash:
                raise ScientificConflict("action intent changed before completion")
            if current.phase is ActionPhase.COMPLETED:
                return current
            record = current.model_copy(
                update={
                    "phase": ActionPhase.COMPLETED,
                    "output_refs": result.output_refs,
                    "result": result,
                }
            )
            self._write(project_id, record)
            return record

    def _write(self, project_id: str, record: ActionRecord) -> None:
        action_id = record.action_id
        path = self._path(project_id, action_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(
            f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp"
        )
        try:
            temporary.write_text(
                record.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            self._replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _path(self, project_id: str, action_id: str) -> Path:
        safe_name = content_hash({"action_id": action_id})
        return self._layout.project_dir(project_id) / "actions" / f"{safe_name}.json"


@dataclass(frozen=True)
class OrchestrationAction:
    action_id: str
    name: str
    event_type: EventType
    actor: str
    inputs: dict[str, JsonValue]
    execute: Callable[[], WorkflowStepResult]
    recover: Callable[[ActionRecord], WorkflowStepResult | None] | None = None
    pause_after: PauseCode | None = None
    pending_approval: PendingApproval | None = None


class StepProvider(Protocol):
    def __call__(
        self,
        state: ProjectState,
        intent: object | None,
    ) -> OrchestrationAction | None: ...


_ERROR_CODES: tuple[tuple[type[RuntimeError], PauseCode], ...] = (
    (CapabilityUnavailable, PauseCode.CAPABILITY_UNAVAILABLE),
    (BudgetExhausted, PauseCode.BUDGET_EXHAUSTED),
    (StepValidationError, PauseCode.VALIDATION_FAILED),
    (ScientificConflict, PauseCode.SCIENTIFIC_CONFLICT),
)


class ResearchOrchestrator:
    def __init__(
        self,
        workflow: WorkflowService,
        ledger: ActionLedger,
        provider: StepProvider,
    ) -> None:
        self._workflow = workflow
        self._ledger = ledger
        self._provider = provider

    def run_until_pause(
        self,
        project_id: str,
        intent: object | None,
        *,
        max_steps: int = 20,
    ) -> OrchestrationResult:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        completed: list[str] = []
        for _ in range(max_steps):
            state = self._workflow.status(project_id)
            action = self._provider(state, intent)
            intent = None
            if action is None:
                return self._state_pause(project_id, state, completed)
            try:
                record = self._ledger.get(project_id, action.action_id)
                expected_hash = content_hash(action.inputs)
                if record is not None and (
                    record.input_hash != expected_hash
                    or record.expected_revision != state.revision
                ):
                    raise ScientificConflict(
                        "recorded action conflicts with current authoritative inputs"
                    )
                if record is None:
                    record = self._ledger.begin(
                        project_id,
                        action.action_id,
                        state.phase.value,
                        action.inputs,
                        state.revision,
                    )
                    result = action.execute()
                    if result.status is StepStatus.FAILED:
                        raise StepValidationError(result.error_code or "step failed")
                    if result.status is StepStatus.WAITING:
                        return self._pause(
                            state,
                            completed,
                            PauseCode.EXTERNAL_STATE_UNCERTAIN,
                            "External state is still pending or uncertain.",
                            requires_user_action=False,
                        )
                    record = self._ledger.complete(project_id, record, result)
                elif record.phase is ActionPhase.INTENT:
                    if action.recover is None:
                        return self._pause(
                            state,
                            completed,
                            PauseCode.EXTERNAL_STATE_UNCERTAIN,
                            "An incomplete action intent requires recovery before replay.",
                            requires_user_action=True,
                        )
                    recovered = action.recover(record)
                    if recovered is None or recovered.status is StepStatus.WAITING:
                        return self._pause(
                            state,
                            completed,
                            PauseCode.EXTERNAL_STATE_UNCERTAIN,
                            "Action recovery has not established a final result.",
                            requires_user_action=False,
                        )
                    if recovered.status is StepStatus.FAILED:
                        raise StepValidationError(recovered.error_code or "step failed")
                    record = self._ledger.complete(project_id, record, recovered)
                self._append_action_event(project_id, state, action, record)
            except RuntimeError as exc:
                code = next(
                    (pause for error_type, pause in _ERROR_CODES if isinstance(exc, error_type)),
                    PauseCode.TERMINAL_FAILURE,
                )
                return self._pause(
                    state,
                    completed,
                    code,
                    str(exc) or code.value,
                    requires_user_action=code is not PauseCode.BUDGET_EXHAUSTED,
                )

            completed.append(action.name)
            new_state = self._workflow.status(project_id)
            if action.pause_after is not None:
                return self._pause(
                    new_state,
                    completed,
                    action.pause_after,
                    f"Completed {action.name}; review is required before continuing.",
                    pending=action.pending_approval,
                    requires_user_action=True,
                )

        state = self._workflow.status(project_id)
        return self._pause(
            state,
            completed,
            PauseCode.BUDGET_EXHAUSTED,
            "The per-call orchestration step budget was reached; progress is recoverable.",
            requires_user_action=False,
        )

    def _append_action_event(
        self,
        project_id: str,
        state: ProjectState,
        action: OrchestrationAction,
        record: ActionRecord,
    ) -> None:
        events = self._workflow.event_store.read(project_id)
        if any(
            event.payload.get("action_id") == action.action_id for event in events
        ):
            return
        pending = (
            action.pending_approval.model_dump(mode="json")
            if action.pending_approval is not None
            else None
        )
        event = make_event(
            project_id,
            state.revision + 1,
            action.event_type,
            action.actor,
            {
                "action_id": action.action_id,
                "action_name": action.name,
                "input_hash": record.input_hash,
                "expected_revision": state.revision,
                "output_refs": list(record.output_refs),
                "pending_approval": pending,
            },
            previous_hash=state.last_event_hash,
        )
        self._workflow.event_store.append(event, expected_revision=state.revision)

    def _state_pause(
        self,
        project_id: str,
        state: ProjectState,
        completed: list[str],
    ) -> OrchestrationResult:
        if state.phase in {
            WorkflowPhase.DESIGN_REVIEW,
            WorkflowPhase.PLAN_REVIEW,
            WorkflowPhase.SUBMISSION_REVIEW,
        }:
            last = self._workflow.event_store.read(project_id)[-1]
            raw_pending = last.payload.get("pending_approval")
            pending = (
                PendingApproval.model_validate(raw_pending)
                if isinstance(raw_pending, dict)
                else PendingApproval(
                    artifact_type=state.phase.value,
                    artifact_version=1,
                    artifact_hash=last.event_hash,
                    proposed_action=f"approve {state.phase.value}",
                )
            )
            return self._pause(
                state,
                completed,
                PauseCode.APPROVAL_REQUIRED,
                "A hash-bound artifact is waiting for approval.",
                pending=pending,
                requires_user_action=True,
            )
        return self._pause(
            state,
            completed,
            PauseCode.USER_INPUT_REQUIRED,
            "More user input is required before a safe next step is available.",
            requires_user_action=True,
        )

    @staticmethod
    def _pause(
        state: ProjectState,
        completed: list[str],
        code: PauseCode,
        message: str,
        *,
        pending: PendingApproval | None = None,
        requires_user_action: bool,
    ) -> OrchestrationResult:
        return OrchestrationResult(
            project_id=state.project_id,
            phase=state.phase,
            completed_steps=tuple(completed),
            pause_code=code,
            message=message,
            pending_approval=pending,
            unresolved_questions=(),
            next_safe_actions=(
                "review and approve the pending artifact"
                if code is PauseCode.APPROVAL_REQUIRED
                else "resume from authoritative project state",
            ),
            requires_user_action=requires_user_action,
            model_sources=(),
            evidence_sources=(),
        )
