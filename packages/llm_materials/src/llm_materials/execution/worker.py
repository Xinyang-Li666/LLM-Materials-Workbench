"""Lease-based durable server execution worker."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

from .ledger import ExecutionLedger, LeaseToken, SubmissionIntent
from .models import ExecutionAttempt, NormalizedExecutionState


@dataclass(frozen=True)
class BackendObservation:
    scheduler_job_id: str | None
    raw_state: str


class SubmissionUncertainError(RuntimeError):
    """The scheduler may have accepted a submission whose receipt was lost."""


class BackendStatusUnavailableError(RuntimeError):
    """A scheduler receipt exists, but its current state cannot be queried."""


class ExecutionBackend(Protocol):
    def submit(self, attempt: ExecutionAttempt) -> BackendObservation: ...

    def reconcile(self, attempt: ExecutionAttempt) -> BackendObservation: ...

    def reconcile_intent(
        self, attempt: ExecutionAttempt, intent: SubmissionIntent
    ) -> BackendObservation | None: ...


class ExecutionWorker:
    def __init__(
        self,
        worker_id: str,
        ledger: ExecutionLedger,
        backend: ExecutionBackend,
        *,
        lease_seconds: int = 60,
    ) -> None:
        if not worker_id.strip():
            raise ValueError("worker_id must not be empty")
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        self.worker_id = worker_id
        self.ledger = ledger
        self.backend = backend
        self.lease_seconds = lease_seconds
        self._leases: dict[str, LeaseToken] = {}

    def run_once(self, attempt_id: str, *, now: datetime | None = None) -> bool:
        timestamp = now or datetime.now(UTC)
        attempt = self.ledger.get_attempt(attempt_id)
        if not self._ready(attempt):
            return False
        acquired = self.ledger.acquire_lease(
            attempt_id,
            self.worker_id,
            now=timestamp,
            expires_at=timestamp + timedelta(seconds=self.lease_seconds),
        )
        if not acquired:
            return False
        token = acquired
        self._leases[attempt_id] = token
        attempt = self.ledger.get_attempt(attempt_id)
        observation: BackendObservation | None
        try:
            if attempt.normalized_state is NormalizedExecutionState.UNSUBMITTED:
                try:
                    intent = self.ledger.get_submission_intent(attempt_id)
                except KeyError:
                    intent = self.ledger.record_submission_intent(attempt, lease_token=token)
                    try:
                        observation = self.backend.submit(attempt)
                    except SubmissionUncertainError:
                        observation = self.backend.reconcile_intent(attempt, intent)
                        if observation is None:
                            self.ledger.mark_submission_uncertain(attempt_id, lease_token=token)
                            self.ledger.append_state(
                                attempt_id,
                                "submission_uncertain",
                                lease_token=token,
                            )
                            return True
                else:
                    observation = self.backend.reconcile_intent(attempt, intent)
                    if observation is None:
                        self.ledger.mark_submission_uncertain(attempt_id, lease_token=token)
                        self.ledger.append_state(
                            attempt_id, "submission_uncertain", lease_token=token
                        )
                        return True
            elif attempt.normalized_state is NormalizedExecutionState.SUBMISSION_UNCERTAIN:
                intent = self.ledger.get_submission_intent(attempt_id)
                observation = self.backend.reconcile_intent(attempt, intent)
                if observation is None:
                    return True
            elif attempt.normalized_state in {
                NormalizedExecutionState.WAITING,
                NormalizedExecutionState.RUNNING,
                NormalizedExecutionState.COMPLETING,
                NormalizedExecutionState.NEEDS_ATTENTION,
            }:
                observation = self.backend.reconcile(attempt)
            else:
                return True
        except BackendStatusUnavailableError:
            if not self.ledger.is_current_lease(token):
                return True
            current = self.ledger.get_attempt(attempt_id)
            if current.raw_state != "unknown":
                self.ledger.append_state(attempt_id, "unknown", lease_token=token)
            return True
        assert observation is not None
        if not self.ledger.is_current_lease(token):
            return True
        if observation.scheduler_job_id is not None:
            self.ledger.record_submission_receipt(
                attempt_id,
                observation.scheduler_job_id,
                lease_token=token,
            )
        current = self.ledger.get_attempt(attempt_id)
        if observation.raw_state != current.raw_state:
            self.ledger.append_state(
                attempt_id, observation.raw_state, lease_token=token
            )
        return True

    def status(self, attempt_id: str) -> ExecutionAttempt:
        return self.ledger.get_attempt(attempt_id)

    def has_submission_intent(self, attempt_id: str) -> bool:
        try:
            self.ledger.get_submission_intent(attempt_id)
        except KeyError:
            return False
        return True

    def renew(self, attempt_id: str, *, now: datetime | None = None) -> bool:
        timestamp = now or datetime.now(UTC)
        token = self._leases.get(attempt_id)
        if token is None:
            return False
        return self.ledger.renew_lease(
            token,
            now=timestamp,
            expires_at=timestamp + timedelta(seconds=self.lease_seconds),
        )

    def _ready(self, attempt: ExecutionAttempt) -> bool:
        reserved = attempt.reserved_budget
        has_budget = reserved.cpu_hours > 0 or reserved.gpu_hours > 0
        return has_budget and self.ledger.dependencies_finished(attempt.task_id)
