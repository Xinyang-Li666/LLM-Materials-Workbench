"""Cancellation and retry coordination across workflow and DPDispatcher."""

from typing import Protocol

from .ledger import (
    CancellationIntent,
    CancellationPhase,
    ExecutionLedger,
)
from .models import ExecutionAttempt, NormalizedExecutionState
from .worker import BackendObservation

__all__ = [
    "CancellationCoordinator",
    "CancellationPhase",
    "RetryBudgetError",
    "RetryCoordinator",
]


class CancellationBackend(Protocol):
    def cancel(self, attempt: ExecutionAttempt) -> BackendObservation: ...


class RetryBudgetError(RuntimeError):
    """Raised when retry would exceed total attempts or override cancellation."""


class CancellationCoordinator:
    def __init__(self, ledger: ExecutionLedger, backend: CancellationBackend) -> None:
        self.ledger = ledger
        self.backend = backend

    def cancel(
        self,
        attempt_id: str,
        *,
        reason: str,
        requested_task_ids: list[str] | None = None,
        grouped_task_ids: list[str] | None = None,
    ) -> CancellationIntent:
        attempt = self.ledger.get_attempt(attempt_id)
        requested = requested_task_ids or [attempt.task_id]
        grouped = grouped_task_ids or [attempt.task_id]
        intent = self.ledger.record_cancellation_intent(
            attempt_id,
            reason,
            requested_task_ids=requested,
            grouped_task_ids=grouped,
        )
        if intent.phase is not CancellationPhase.REQUESTED:
            return intent
        if intent.collateral_task_ids:
            return self.ledger.update_cancellation(
                attempt_id,
                CancellationPhase.NEEDS_USER_DECISION,
                backend_message="cancelling this scheduler job affects grouped tasks",
            )
        if attempt.normalized_state is NormalizedExecutionState.FINISHED:
            return self.ledger.update_cancellation(
                attempt_id,
                CancellationPhase.CONFIRMED,
                backend_message="job was already finished; no scheduler cancellation was sent",
            )
        if attempt.scheduler_job_id is None:
            self.ledger.append_state(attempt_id, "cancelled")
            return self.ledger.update_cancellation(
                attempt_id,
                CancellationPhase.CONFIRMED,
                backend_message="unsubmitted attempt cancelled locally",
            )
        try:
            observation = self.backend.cancel(attempt)
        except Exception as exc:
            self.ledger.update_cancellation(
                attempt_id, CancellationPhase.FAILED, backend_message=str(exc)
            )
            raise
        self.ledger.append_state(attempt_id, observation.raw_state)
        final = self.ledger.get_attempt(attempt_id)
        phase = (
            CancellationPhase.CONFIRMED
            if final.normalized_state
            in {
                NormalizedExecutionState.TERMINATED,
                NormalizedExecutionState.FAILED,
                NormalizedExecutionState.FINISHED,
            }
            else CancellationPhase.REQUESTED
        )
        return self.ledger.update_cancellation(
            attempt_id, phase, backend_message=observation.raw_state
        )


class RetryCoordinator:
    def __init__(self, ledger: ExecutionLedger, *, max_attempts: int) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self.ledger = ledger
        self.max_attempts = max_attempts

    def record_retry(
        self,
        previous_attempt_id: str,
        retry: ExecutionAttempt,
        *,
        source: str,
    ) -> ExecutionAttempt:
        if not source.strip():
            raise RetryBudgetError("retry source must not be empty")
        previous = self.ledger.get_attempt(previous_attempt_id)
        try:
            self.ledger.get_cancellation_intent(previous_attempt_id)
        except KeyError:
            pass
        else:
            raise RetryBudgetError("cancel intent forbids automatic retry")
        attempts = self.ledger.attempts_for_task(previous.task_id)
        if len(attempts) >= self.max_attempts:
            raise RetryBudgetError("max_attempts budget would be exceeded")
        recorded = self.ledger.record_retry(previous_attempt_id, retry)
        self.ledger.record_retry_source(previous_attempt_id, retry.attempt_id, source)
        return recorded
