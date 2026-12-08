"""Authoritative session-resume view built without chat-history reconstruction."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Annotated, Protocol

from pydantic import AwareDatetime, Field, field_validator

from ..analysis.models import TerminalStatus
from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from ..contracts.execution import ApprovalStage
from ..execution.models import NormalizedExecutionState


class CancellationSyncState(StrEnum):
    NONE = "none"
    REQUESTED = "requested"
    CONFIRMED = "confirmed"
    FAILED = "failed"
    NEEDS_USER_DECISION = "needs_user_decision"


class ReconciliationStatus(StrEnum):
    CURRENT = "current"
    REQUIRED = "required"


class RecoveryAuthority(StrEnum):
    PERSISTENT_STATE = "persistent_state"


class ApprovalVersion(StrictContract):
    stage: ApprovalStage
    artifact_version: Annotated[int, Field(ge=1)]
    artifact_hash: Sha256Hex


class TaskResumeItem(StrictContract):
    task_id: NonEmptyStr
    normalized_state: NormalizedExecutionState
    scheduler_job_id: NonEmptyStr | None
    failure_code: NonEmptyStr | None
    last_local_sequence: Annotated[int, Field(ge=0)]
    observed_remote_sequence: Annotated[int, Field(ge=0)]
    cancellation_state: CancellationSyncState


class AnalysisResumeItem(StrictContract):
    analysis_id: NonEmptyStr
    terminal_status: TerminalStatus
    completed_at: AwareDatetime
    artifact_ref: NonEmptyStr


class PendingQuestion(StrictContract):
    question_id: NonEmptyStr
    text: NonEmptyStr
    decision_ref: NonEmptyStr


class NextActionResumeItem(StrictContract):
    proposal_id: NonEmptyStr
    action: NonEmptyStr
    status: NonEmptyStr


class AuthoritativeSessionData(StrictContract):
    project_id: NonEmptyStr
    event_revision: Annotated[int, Field(ge=1)]
    last_event_hash: Sha256Hex
    approvals: tuple[ApprovalVersion, ...]
    tasks: tuple[TaskResumeItem, ...]
    analyses: tuple[AnalysisResumeItem, ...]
    pending_questions: tuple[PendingQuestion, ...]
    next_action: NextActionResumeItem | None
    reasoning_phase: NonEmptyStr | None = None
    model_sources: tuple[NonEmptyStr, ...] = ()
    cache_updated_at: AwareDatetime

    @field_validator("approvals")
    @classmethod
    def require_unique_approval_stages(
        cls, values: tuple[ApprovalVersion, ...]
    ) -> tuple[ApprovalVersion, ...]:
        stages = tuple(item.stage for item in values)
        if len(stages) != len(set(stages)):
            raise ValueError("approval stages must be unique in a resume snapshot")
        return values

    @field_validator("tasks")
    @classmethod
    def require_unique_tasks(
        cls, values: tuple[TaskResumeItem, ...]
    ) -> tuple[TaskResumeItem, ...]:
        identifiers = tuple(item.task_id for item in values)
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("task IDs must be unique in a resume snapshot")
        return values


class ReconciliationIssue(StrictContract):
    code: NonEmptyStr
    detail: NonEmptyStr
    task_id: NonEmptyStr | None


class SessionResumeSummary(StrictContract):
    project_id: NonEmptyStr
    authority: RecoveryAuthority
    authoritative_revision: Annotated[int, Field(ge=1)]
    last_event_hash: Sha256Hex
    approved_versions: tuple[ApprovalVersion, ...]
    active_tasks: tuple[TaskResumeItem, ...]
    failed_tasks: tuple[TaskResumeItem, ...]
    recent_analyses: tuple[AnalysisResumeItem, ...]
    pending_questions: tuple[PendingQuestion, ...]
    next_action: NextActionResumeItem | None
    reasoning_phase: NonEmptyStr | None
    model_sources: tuple[NonEmptyStr, ...]
    reconciliation_status: ReconciliationStatus
    reconciliation_issues: tuple[ReconciliationIssue, ...]


class SessionRecoverySource(Protocol):
    def load(self, project_id: str) -> AuthoritativeSessionData: ...


_ACTIVE_STATES = {
    NormalizedExecutionState.UNSUBMITTED,
    NormalizedExecutionState.SUBMISSION_UNCERTAIN,
    NormalizedExecutionState.WAITING,
    NormalizedExecutionState.RUNNING,
    NormalizedExecutionState.COMPLETING,
    NormalizedExecutionState.NEEDS_ATTENTION,
}
_FAILED_STATES = {
    NormalizedExecutionState.FAILED,
    NormalizedExecutionState.TERMINATED,
}


class SessionStateReader:
    """Read one self-contained recovery summary from persistent stores."""

    def __init__(
        self,
        source: SessionRecoverySource,
        *,
        now: Callable[[], datetime] | None = None,
        max_cache_age: timedelta = timedelta(minutes=30),
        recent_analysis_limit: int = 5,
    ) -> None:
        if max_cache_age <= timedelta(0):
            raise ValueError("max_cache_age must be positive")
        if recent_analysis_limit < 1:
            raise ValueError("recent_analysis_limit must be positive")
        self._source = source
        self._now = now or (lambda: datetime.now(UTC))
        self._max_cache_age = max_cache_age
        self._recent_analysis_limit = recent_analysis_limit

    def read(self, project_id: str) -> SessionResumeSummary:
        snapshot = self._source.load(project_id)
        if snapshot.project_id != project_id:
            raise ValueError("recovery source returned a different project")
        issues: list[ReconciliationIssue] = []
        for task in snapshot.tasks:
            if task.observed_remote_sequence > task.last_local_sequence + 1:
                issues.append(
                    ReconciliationIssue(
                        code="SERVER_EVENT_SEQUENCE_GAP",
                        detail=(
                            f"Local sequence {task.last_local_sequence} cannot advance "
                            f"contiguously to observed server sequence "
                            f"{task.observed_remote_sequence}."
                        ),
                        task_id=task.task_id,
                    )
                )
            if task.cancellation_state is CancellationSyncState.REQUESTED:
                issues.append(
                    ReconciliationIssue(
                        code="CANCELLATION_UNCONFIRMED",
                        detail=(
                            "Cancellation was requested but has not been confirmed "
                            "by the backend."
                        ),
                        task_id=task.task_id,
                    )
                )
        if self._now() - snapshot.cache_updated_at > self._max_cache_age:
            issues.append(
                ReconciliationIssue(
                    code="LOCAL_CACHE_STALE",
                    detail=(
                        "The local execution cache is older than the configured "
                        "freshness limit."
                    ),
                    task_id=None,
                )
            )
        recent = tuple(
            sorted(snapshot.analyses, key=lambda item: item.completed_at, reverse=True)[
                : self._recent_analysis_limit
            ]
        )
        return SessionResumeSummary(
            project_id=project_id,
            authority=RecoveryAuthority.PERSISTENT_STATE,
            authoritative_revision=snapshot.event_revision,
            last_event_hash=snapshot.last_event_hash,
            approved_versions=snapshot.approvals,
            active_tasks=tuple(
                item for item in snapshot.tasks if item.normalized_state in _ACTIVE_STATES
            ),
            failed_tasks=tuple(
                item for item in snapshot.tasks if item.normalized_state in _FAILED_STATES
            ),
            recent_analyses=recent,
            pending_questions=snapshot.pending_questions,
            next_action=snapshot.next_action,
            reasoning_phase=snapshot.reasoning_phase,
            model_sources=snapshot.model_sources,
            reconciliation_status=(
                ReconciliationStatus.REQUIRED if issues else ReconciliationStatus.CURRENT
            ),
            reconciliation_issues=tuple(issues),
        )
