"""DPDispatcher-backed submit, reconcile, and cancellation operations."""

from typing import Any, Protocol

from .ledger import SubmissionIntent
from .models import ExecutionAttempt
from .worker import (
    BackendObservation,
    BackendStatusUnavailableError,
    SubmissionUncertainError,
)


class PreparedStore(Protocol):
    def prepared(self, attempt_id: str) -> Any: ...

    def checkpoint(self, attempt_id: str) -> None: ...

    def validate_prepared(self, attempt_id: str) -> None: ...


class DPDispatcherExecutionBackend:
    """Keep the durable worker decoupled from DPDispatcher's runtime objects."""

    def __init__(self, prepared_store: PreparedStore) -> None:
        self.prepared_store = prepared_store

    def submit(self, attempt: ExecutionAttempt) -> BackendObservation:
        self.prepared_store.validate_prepared(attempt.attempt_id)
        submission = self._submission(attempt)
        try:
            submission.run_submission(exit_on_submit=True, clean=False)
        except Exception as exc:
            if self._job(submission).job_id is not None:
                self.prepared_store.checkpoint(attempt.attempt_id)
            raise SubmissionUncertainError(str(exc)) from exc
        observation = self._observation(submission)
        if observation.scheduler_job_id is None:
            raise SubmissionUncertainError("DPDispatcher returned no scheduler job id")
        self.prepared_store.checkpoint(attempt.attempt_id)
        return observation

    def reconcile(self, attempt: ExecutionAttempt) -> BackendObservation:
        submission = self._submission(attempt)
        self._restore_job_id(submission, attempt.scheduler_job_id)
        try:
            submission.update_submission_state()
        except Exception as exc:
            raise BackendStatusUnavailableError(str(exc)) from exc
        self.prepared_store.checkpoint(attempt.attempt_id)
        return self._observation(submission)

    def reconcile_intent(
        self, attempt: ExecutionAttempt, _intent: SubmissionIntent
    ) -> BackendObservation | None:
        submission = self._submission(attempt)
        submission.try_recover_from_json()
        self._verify_identity(submission, attempt)
        self._restore_job_id(submission, attempt.scheduler_job_id)
        if self._job(submission).job_id is None:
            return None
        try:
            submission.update_submission_state()
        except Exception as exc:
            raise BackendStatusUnavailableError(str(exc)) from exc
        self.prepared_store.checkpoint(attempt.attempt_id)
        return self._observation(submission)

    def cancel(self, attempt: ExecutionAttempt) -> BackendObservation:
        submission = self._submission(attempt)
        job = self._job(submission)
        self._restore_job_id(submission, attempt.scheduler_job_id)
        if job.job_id is None:
            raise RuntimeError("cannot cancel a DPDispatcher job without scheduler id")
        submission.machine.kill(job)
        submission.update_submission_state()
        self.prepared_store.checkpoint(attempt.attempt_id)
        return self._observation(submission)

    def _submission(self, attempt: ExecutionAttempt) -> Any:
        submission = self.prepared_store.prepared(attempt.attempt_id).submission
        self._verify_identity(submission, attempt)
        return submission

    @classmethod
    def _verify_identity(cls, submission: Any, attempt: ExecutionAttempt) -> None:
        job = cls._job(submission)
        if (
            submission.submission_hash != attempt.submission_hash
            or job.job_hash != attempt.job_hash
        ):
            raise BackendStatusUnavailableError(
                "prepared submission/job identity differs from the execution ledger"
            )

    @staticmethod
    def _job(submission: Any) -> Any:
        jobs = submission.belonging_jobs
        if len(jobs) != 1:
            raise RuntimeError("execution backend requires exactly one DPDispatcher job")
        return jobs[0]

    @classmethod
    def _observation(cls, submission: Any) -> BackendObservation:
        job = cls._job(submission)
        state = job.job_state
        raw_state = getattr(state, "name", str(state)).lower()
        scheduler_job_id = None if job.job_id is None else str(job.job_id)
        return BackendObservation(
            scheduler_job_id=scheduler_job_id,
            raw_state=raw_state,
        )

    @classmethod
    def _restore_job_id(cls, submission: Any, scheduler_job_id: str | None) -> None:
        job = cls._job(submission)
        if job.job_id is None and scheduler_job_id is not None:
            register = getattr(job, "register_job_id", None)
            if register is None:
                job.job_id = scheduler_job_id
            else:
                register(scheduler_job_id)
