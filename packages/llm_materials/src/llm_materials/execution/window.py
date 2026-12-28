"""Bounded, lease-aware execution cycles over already prepared attempts."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from filelock import FileLock, Timeout

from .models import ExecutionAttempt, NormalizedExecutionState

_ACTIVE = {
    NormalizedExecutionState.SUBMISSION_UNCERTAIN,
    NormalizedExecutionState.WAITING,
    NormalizedExecutionState.RUNNING,
    NormalizedExecutionState.COMPLETING,
    NormalizedExecutionState.NEEDS_ATTENTION,
}
_UNCERTAIN = {
    NormalizedExecutionState.SUBMISSION_UNCERTAIN,
    NormalizedExecutionState.NEEDS_ATTENTION,
}
_FAILURE = {
    NormalizedExecutionState.FAILED,
    NormalizedExecutionState.TERMINATED,
}


class AttemptWorker(Protocol):
    def status(self, attempt_id: str) -> ExecutionAttempt: ...

    def run_once(self, attempt_id: str) -> bool: ...


class WindowBusy(RuntimeError):
    """Another controller owns the batch cycle lock."""


@dataclass(frozen=True)
class BatchExecutionStatus:
    phase: str
    total_count: int
    unsubmitted_count: int
    active_count: int
    scheduler_success_count: int
    scheduler_failure_count: int
    needs_attention_count: int
    output_complete_count: int
    scientifically_accepted_count: int
    refill_paused: bool
    reconcile_only: bool
    submission_hash: str | None = None
    trial_block: str | None = None
    slot_status: dict | None = None
    observed_at: str | None = None


class SlidingWindowController:
    """Run one short reconciliation/refill cycle without polling or sleeping."""

    def __init__(
        self,
        worker: AttemptWorker,
        *,
        max_unfinished: int,
        lock_path: Path,
        status_path: Path | None = None,
        can_submit: Callable[[str], bool] | None = None,
    ) -> None:
        if max_unfinished < 1:
            raise ValueError("max_unfinished must be positive")
        self.can_submit = can_submit
        self.worker = worker
        self.max_unfinished = max_unfinished
        self.lock = FileLock(lock_path, timeout=0)
        self.status_path = status_path

    def run_cycle(
        self,
        attempt_ids: list[str],
        *,
        output_complete_ids: set[str] | None = None,
        scientifically_accepted_ids: set[str] | None = None,
        reconcile_only: bool = False,
        describe: Callable[[BatchExecutionStatus], BatchExecutionStatus] | None = None,
    ) -> BatchExecutionStatus:
        if len(attempt_ids) != len(set(attempt_ids)):
            raise ValueError("attempt_ids must not contain duplicates")
        try:
            with self.lock:
                status = self._run_locked(
                    attempt_ids,
                    output_complete_ids=output_complete_ids or set(),
                    scientifically_accepted_ids=scientifically_accepted_ids or set(),
                    reconcile_only=reconcile_only,
                )
                if describe is not None:
                    status = describe(status)
                self._write_status(status)
                return status
        except Timeout as exc:
            raise WindowBusy("another controller is updating this batch") from exc

    def _run_locked(
        self,
        attempt_ids: list[str],
        *,
        output_complete_ids: set[str],
        scientifically_accepted_ids: set[str],
        reconcile_only: bool,
    ) -> BatchExecutionStatus:
        states = self._states(attempt_ids)
        has_intent = getattr(self.worker, "has_submission_intent", None)
        for attempt_id in attempt_ids:
            if states[attempt_id] in _ACTIVE or (
                states[attempt_id] is NormalizedExecutionState.UNSUBMITTED
                and callable(has_intent)
                and has_intent(attempt_id)
            ):
                self.worker.run_once(attempt_id)
        states = self._states(attempt_ids)
        replaced = getattr(self, "replaced_failures", set())
        refill_paused = any(state in _UNCERTAIN | _FAILURE and not (
            state is NormalizedExecutionState.FAILED and aid in replaced)
            for aid,state in states.items())
        active_count = sum(state in _ACTIVE for state in states.values())
        if not refill_paused and not reconcile_only:
            for attempt_id in attempt_ids:
                if active_count >= self.max_unfinished:
                    break
                if states[attempt_id] is not NormalizedExecutionState.UNSUBMITTED:
                    continue
                if self.can_submit is not None and not self.can_submit(attempt_id):
                    break
                self.worker.run_once(attempt_id)
                current = self.worker.status(attempt_id).normalized_state
                states[attempt_id] = current
                if current in _ACTIVE:
                    active_count += 1
                if current in _UNCERTAIN | _FAILURE:
                    refill_paused = True
                    break
        return self._summarize(
            attempt_ids,
            states,
            output_complete_ids=output_complete_ids,
            scientifically_accepted_ids=scientifically_accepted_ids,
            refill_paused=refill_paused,
            reconcile_only=reconcile_only,
        )

    def _write_status(self, status: BatchExecutionStatus) -> None:
        if self.status_path is None:
            return
        target = self.status_path.resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as stream:
                json.dump(asdict(status), stream, indent=2, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def _states(self, attempt_ids: list[str]) -> dict[str, NormalizedExecutionState]:
        return {
            attempt_id: self.worker.status(attempt_id).normalized_state
            for attempt_id in attempt_ids
        }

    @staticmethod
    def _summarize(
        attempt_ids: list[str],
        states: dict[str, NormalizedExecutionState],
        *,
        output_complete_ids: set[str],
        scientifically_accepted_ids: set[str],
        refill_paused: bool,
        reconcile_only: bool,
    ) -> BatchExecutionStatus:
        known = set(attempt_ids)
        if not output_complete_ids <= known or not scientifically_accepted_ids <= known:
            raise ValueError("validation identifiers must belong to this batch")
        success = sum(state is NormalizedExecutionState.FINISHED for state in states.values())
        failures = sum(state in _FAILURE for state in states.values())
        active = sum(state in _ACTIVE for state in states.values())
        unsubmitted = sum(
            state is NormalizedExecutionState.UNSUBMITTED for state in states.values()
        )
        attention = sum(state in _UNCERTAIN for state in states.values())
        if attention:
            phase = "needs_attention"
        elif active or unsubmitted:
            phase = "executing"
        elif failures:
            phase = "scheduler_complete_with_failures"
        elif len(output_complete_ids) < len(attempt_ids):
            phase = "scheduler_complete_awaiting_output_validation"
        elif len(scientifically_accepted_ids) < len(attempt_ids):
            phase = "output_complete_awaiting_scientific_acceptance"
        else:
            phase = "scientifically_accepted"
        return BatchExecutionStatus(
            phase=phase,
            total_count=len(attempt_ids),
            unsubmitted_count=unsubmitted,
            active_count=active,
            scheduler_success_count=success,
            scheduler_failure_count=failures,
            needs_attention_count=attention,
            output_complete_count=len(output_complete_ids),
            scientifically_accepted_count=len(scientifically_accepted_ids),
            refill_paused=refill_paused,
            reconcile_only=reconcile_only,
        )
