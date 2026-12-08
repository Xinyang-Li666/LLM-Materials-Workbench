"""Durable SQLite ledger for task, attempt, job, and state provenance."""

import sqlite3
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

from pydantic import AwareDatetime, Field, model_validator

from llm_materials.contracts.common import NonEmptyStr, StrictContract
from llm_materials.workflow.approval import content_hash

from .models import ExecutionAttempt, ExecutionTask, NormalizedExecutionState
from .state_map import map_dispatcher_state


class LedgerConflict(RuntimeError):
    """Raised when an identifier is reused for different execution data."""


class SubmissionIntentPhase(StrEnum):
    INTENT_RECORDED = "INTENT_RECORDED"
    UNCERTAIN = "UNCERTAIN"
    RECEIVED = "RECEIVED"


class CancellationPhase(StrEnum):
    REQUESTED = "REQUESTED"
    CONFIRMED = "CONFIRMED"
    NEEDS_USER_DECISION = "NEEDS_USER_DECISION"
    FAILED = "FAILED"


class ExecutionEventKind(StrEnum):
    OBSERVATION = "observation"
    RECONCILIATION = "reconciliation"


class SubmissionIntent(StrictContract):
    attempt_id: NonEmptyStr
    idempotency_key: NonEmptyStr
    phase: SubmissionIntentPhase
    scheduler_job_id: NonEmptyStr | None
    created_at: AwareDatetime
    updated_at: AwareDatetime


class LeaseToken(StrictContract):
    attempt_id: NonEmptyStr
    owner_id: NonEmptyStr
    generation: Annotated[int, Field(ge=1)]
    expires_at: AwareDatetime


class CancellationIntent(StrictContract):
    attempt_id: NonEmptyStr
    reason: NonEmptyStr
    requested_task_ids: list[NonEmptyStr]
    grouped_task_ids: list[NonEmptyStr]
    collateral_task_ids: list[NonEmptyStr]
    phase: CancellationPhase
    backend_message: str | None
    created_at: AwareDatetime
    updated_at: AwareDatetime


class ExecutionStateEvent(StrictContract):
    attempt_id: NonEmptyStr
    sequence: Annotated[int, Field(ge=1)]
    raw_state: NonEmptyStr
    normalized_state: NormalizedExecutionState
    retry_allowed: bool
    occurred_at: AwareDatetime
    event_kind: ExecutionEventKind = ExecutionEventKind.OBSERVATION
    source: NonEmptyStr | None = None
    reason: NonEmptyStr | None = None
    corrects_sequence: Annotated[int, Field(ge=1)] | None = None
    evidence_refs: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def reconciliation_has_provenance(self) -> Self:
        if self.event_kind is ExecutionEventKind.RECONCILIATION and (
            self.source is None
            or self.reason is None
            or self.corrects_sequence is None
        ):
            raise ValueError(
                "reconciliation events require source, reason, and corrects_sequence"
            )
        return self


class ExecutionLedger:
    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        connection = self._connect()
        try:
            with connection:
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS execution_task (
                        task_id TEXT PRIMARY KEY,
                        run_id TEXT NOT NULL,
                        body TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS execution_attempt (
                        attempt_id TEXT PRIMARY KEY,
                        task_id TEXT NOT NULL REFERENCES execution_task(task_id),
                        cluster_id TEXT NOT NULL,
                        scheduler_job_id TEXT,
                        retry_index INTEGER NOT NULL,
                        body TEXT NOT NULL,
                        UNIQUE(cluster_id, scheduler_job_id)
                    );
                    CREATE TABLE IF NOT EXISTS execution_event (
                        attempt_id TEXT NOT NULL REFERENCES execution_attempt(attempt_id),
                        sequence INTEGER NOT NULL,
                        body TEXT NOT NULL,
                        PRIMARY KEY(attempt_id, sequence)
                    );
                    CREATE TABLE IF NOT EXISTS execution_lease (
                        attempt_id TEXT PRIMARY KEY REFERENCES execution_attempt(attempt_id),
                        owner_id TEXT NOT NULL,
                        generation INTEGER NOT NULL DEFAULT 0,
                        expires_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS submission_intent (
                        attempt_id TEXT PRIMARY KEY REFERENCES execution_attempt(attempt_id),
                        idempotency_key TEXT NOT NULL UNIQUE,
                        body TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS cancellation_intent (
                        attempt_id TEXT PRIMARY KEY REFERENCES execution_attempt(attempt_id),
                        body TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS execution_retry (
                        new_attempt_id TEXT PRIMARY KEY REFERENCES execution_attempt(attempt_id),
                        previous_attempt_id TEXT NOT NULL REFERENCES execution_attempt(attempt_id),
                        source TEXT NOT NULL
                    );
                    """
                )
                lease_columns = {
                    row[1]
                    for row in connection.execute("PRAGMA table_info(execution_lease)")
                }
                if "generation" not in lease_columns:
                    connection.execute(
                        "ALTER TABLE execution_lease ADD COLUMN generation "
                        "INTEGER NOT NULL DEFAULT 0"
                    )
        finally:
            connection.close()

    def register_task(self, task: ExecutionTask) -> ExecutionTask:
        body = task.model_dump_json()
        connection = self._connect()
        try:
            with connection:
                existing = connection.execute(
                    "SELECT body FROM execution_task WHERE task_id = ?", (task.task_id,)
                ).fetchone()
                if existing is not None:
                    if existing[0] != body:
                        raise LedgerConflict("task identifier has different content")
                    return task
                connection.execute(
                    "INSERT INTO execution_task(task_id, run_id, body) VALUES (?, ?, ?)",
                    (task.task_id, task.run_id, body),
                )
        finally:
            connection.close()
        return task

    def get_task(self, task_id: str) -> ExecutionTask:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT body FROM execution_task WHERE task_id = ?", (task_id,)
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise KeyError(task_id)
        return ExecutionTask.model_validate_json(row[0])

    def record_attempt(self, attempt: ExecutionAttempt) -> ExecutionAttempt:
        self.get_task(attempt.task_id)
        body = attempt.model_dump_json()
        connection = self._connect()
        try:
            with connection:
                existing = connection.execute(
                    "SELECT body FROM execution_attempt WHERE attempt_id = ?",
                    (attempt.attempt_id,),
                ).fetchone()
                if existing is not None:
                    if existing[0] != body:
                        raise LedgerConflict("attempt identifier has different content")
                    return attempt
                try:
                    connection.execute(
                        """
                        INSERT INTO execution_attempt(
                            attempt_id, task_id, cluster_id, scheduler_job_id, retry_index, body
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            attempt.attempt_id,
                            attempt.task_id,
                            attempt.cluster_id,
                            attempt.scheduler_job_id,
                            attempt.retry_index,
                            body,
                        ),
                    )
                except sqlite3.IntegrityError as exc:
                    raise LedgerConflict(
                        "scheduler job identifier already exists in this cluster"
                    ) from exc
        finally:
            connection.close()
        return attempt

    def get_attempt(self, attempt_id: str) -> ExecutionAttempt:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT body FROM execution_attempt WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise KeyError(attempt_id)
        return ExecutionAttempt.model_validate_json(row[0])

    def append_state(
        self,
        attempt_id: str,
        raw_state: object,
        *,
        lease_token: LeaseToken | None = None,
    ) -> ExecutionStateEvent:
        return self._append_state(
            attempt_id,
            raw_state,
            lease_token=lease_token,
        )

    def reconcile_state(
        self,
        attempt_id: str,
        raw_state: object,
        *,
        source: str,
        reason: str,
        evidence_refs: tuple[str, ...] = (),
        lease_token: LeaseToken | None = None,
    ) -> ExecutionStateEvent:
        existing = self.events(attempt_id)
        if not existing:
            raise LedgerConflict("state reconciliation requires a prior event")
        return self._append_state(
            attempt_id,
            raw_state,
            lease_token=lease_token,
            event_kind=ExecutionEventKind.RECONCILIATION,
            source=source,
            reason=reason,
            corrects_sequence=existing[-1].sequence,
            evidence_refs=evidence_refs,
        )

    def _append_state(
        self,
        attempt_id: str,
        raw_state: object,
        *,
        lease_token: LeaseToken | None = None,
        event_kind: ExecutionEventKind = ExecutionEventKind.OBSERVATION,
        source: str | None = None,
        reason: str | None = None,
        corrects_sequence: int | None = None,
        evidence_refs: tuple[str, ...] = (),
    ) -> ExecutionStateEvent:
        attempt = self.get_attempt(attempt_id)
        mapped = map_dispatcher_state(raw_state)
        now = datetime.now(UTC)
        updated = attempt.model_copy(
            update={
                "raw_state": mapped.raw_state,
                "normalized_state": mapped.normalized_state,
                "updated_at": now,
            }
        )
        connection = self._connect()
        try:
            with connection:
                self._require_lease(connection, lease_token)
                row = connection.execute(
                    "SELECT COALESCE(MAX(sequence), 0) FROM execution_event WHERE attempt_id = ?",
                    (attempt_id,),
                ).fetchone()
                sequence = int(row[0]) + 1
                event = ExecutionStateEvent(
                    attempt_id=attempt_id,
                    sequence=sequence,
                    raw_state=mapped.raw_state,
                    normalized_state=mapped.normalized_state,
                    retry_allowed=mapped.retry_allowed,
                    occurred_at=now,
                    event_kind=event_kind,
                    source=source,
                    reason=reason,
                    corrects_sequence=corrects_sequence,
                    evidence_refs=evidence_refs,
                )
                connection.execute(
                    "INSERT INTO execution_event(attempt_id, sequence, body) VALUES (?, ?, ?)",
                    (attempt_id, sequence, event.model_dump_json()),
                )
                connection.execute(
                    "UPDATE execution_attempt SET body = ? WHERE attempt_id = ?",
                    (updated.model_dump_json(), attempt_id),
                )
        finally:
            connection.close()
        return event

    def events(self, attempt_id: str) -> list[ExecutionStateEvent]:
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT body FROM execution_event WHERE attempt_id = ? ORDER BY sequence",
                (attempt_id,),
            ).fetchall()
        finally:
            connection.close()
        return [ExecutionStateEvent.model_validate_json(row[0]) for row in rows]

    def set_scheduler_job(self, attempt_id: str, scheduler_job_id: str) -> ExecutionAttempt:
        attempt = self.get_attempt(attempt_id)
        if attempt.scheduler_job_id not in {None, scheduler_job_id}:
            raise LedgerConflict("attempt already has a different scheduler job identifier")
        updated = attempt.model_copy(update={"scheduler_job_id": scheduler_job_id})
        connection = self._connect()
        try:
            with connection:
                try:
                    connection.execute(
                        """
                        UPDATE execution_attempt
                        SET scheduler_job_id = ?, body = ?
                        WHERE attempt_id = ?
                        """,
                        (scheduler_job_id, updated.model_dump_json(), attempt_id),
                    )
                except sqlite3.IntegrityError as exc:
                    raise LedgerConflict(
                        "scheduler job identifier already exists in this cluster"
                    ) from exc
        finally:
            connection.close()
        return updated

    def record_submission_intent(
        self,
        attempt: ExecutionAttempt,
        *,
        lease_token: LeaseToken | None = None,
    ) -> SubmissionIntent:
        stored = self.get_attempt(attempt.attempt_id)
        if stored != attempt:
            raise LedgerConflict("submission intent attempt does not match ledger")
        key = self._submission_intent_key(attempt)
        connection = self._connect()
        try:
            with connection:
                self._require_lease(connection, lease_token)
                intent, _ = self._record_submission_intent(connection, attempt.attempt_id, key)
                return intent
        except sqlite3.IntegrityError as exc:
            raise LedgerConflict("idempotency key belongs to another attempt") from exc
        finally:
            connection.close()

    def acquire_submission_intent(
        self,
        attempt: ExecutionAttempt,
        *,
        lease_token: LeaseToken,
        now: datetime,
    ) -> tuple[SubmissionIntent, bool]:
        """Return the intent and whether this call inserted and committed it.

        A current lease for this attempt must be unexpired at the supplied
        effective time. An existing intent is returned unchanged with False.
        """
        if lease_token is None or lease_token.attempt_id != attempt.attempt_id:
            raise LedgerConflict("submission intent requires a lease for this attempt")
        if now.utcoffset() is None:
            raise ValueError("submission intent effective time must be timezone-aware")
        now = now.astimezone(UTC)
        connection = self._connect()
        try:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                self._require_lease(connection, lease_token, now=now)
                stored = connection.execute(
                    "SELECT body FROM execution_attempt WHERE attempt_id = ?",
                    (attempt.attempt_id,),
                ).fetchone()
                if stored is None or ExecutionAttempt.model_validate_json(stored[0]) != attempt:
                    raise LedgerConflict("submission intent attempt does not match ledger")
                result = self._record_submission_intent(
                    connection,
                    attempt.attempt_id,
                    self._submission_intent_key(attempt),
                    now=now,
                )
            return result
        except sqlite3.IntegrityError as exc:
            raise LedgerConflict("idempotency key belongs to another attempt") from exc
        finally:
            connection.close()

    @staticmethod
    def _submission_intent_key(attempt: ExecutionAttempt) -> str:
        return content_hash(
            {
                "cluster_id": attempt.cluster_id,
                "submission_hash": attempt.submission_hash,
                "job_hash": attempt.job_hash,
                "retry_index": attempt.retry_index,
            }
        )

    @staticmethod
    def _record_submission_intent(
        connection: sqlite3.Connection,
        attempt_id: str,
        key: str,
        *,
        now: datetime | None = None,
    ) -> tuple[SubmissionIntent, bool]:
        existing = connection.execute(
            "SELECT body FROM submission_intent WHERE attempt_id = ?",
            (attempt_id,),
        ).fetchone()
        if existing is not None:
            intent = SubmissionIntent.model_validate_json(existing[0])
            if intent.idempotency_key != key:
                raise LedgerConflict("submission intent changed for existing attempt")
            return intent, False
        timestamp = now if now is not None else datetime.now(UTC)
        intent = SubmissionIntent(
            attempt_id=attempt_id,
            idempotency_key=key,
            phase=SubmissionIntentPhase.INTENT_RECORDED,
            scheduler_job_id=None,
            created_at=timestamp,
            updated_at=timestamp,
        )
        connection.execute(
            """
            INSERT INTO submission_intent(attempt_id, idempotency_key, body)
            VALUES (?, ?, ?)
            """,
            (attempt_id, key, intent.model_dump_json()),
        )
        return intent, True

    def get_submission_intent(self, attempt_id: str) -> SubmissionIntent:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT body FROM submission_intent WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise KeyError(attempt_id)
        return SubmissionIntent.model_validate_json(row[0])

    def submission_intents(self) -> list[SubmissionIntent]:
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT body FROM submission_intent ORDER BY rowid"
            ).fetchall()
        finally:
            connection.close()
        return [SubmissionIntent.model_validate_json(row[0]) for row in rows]

    def mark_submission_uncertain(
        self, attempt_id: str, *, lease_token: LeaseToken | None = None
    ) -> SubmissionIntent:
        intent = self.get_submission_intent(attempt_id)
        if intent.phase is SubmissionIntentPhase.RECEIVED:
            raise LedgerConflict("received submission cannot become uncertain")
        updated = intent.model_copy(
            update={"phase": SubmissionIntentPhase.UNCERTAIN, "updated_at": datetime.now(UTC)}
        )
        self._update_intent(updated, lease_token=lease_token)
        return updated

    def record_submission_receipt(
        self,
        attempt_id: str,
        scheduler_job_id: str,
        *,
        lease_token: LeaseToken | None = None,
    ) -> SubmissionIntent:
        intent = self.get_submission_intent(attempt_id)
        if intent.scheduler_job_id not in {None, scheduler_job_id}:
            raise LedgerConflict("submission receipt conflicts with existing job identifier")
        attempt = self.get_attempt(attempt_id)
        if attempt.scheduler_job_id not in {None, scheduler_job_id}:
            raise LedgerConflict("attempt already has a different scheduler job identifier")
        updated_attempt = attempt.model_copy(update={"scheduler_job_id": scheduler_job_id})
        updated = intent.model_copy(
            update={
                "phase": SubmissionIntentPhase.RECEIVED,
                "scheduler_job_id": scheduler_job_id,
                "updated_at": datetime.now(UTC),
            }
        )
        connection = self._connect()
        try:
            with connection:
                self._require_lease(connection, lease_token)
                try:
                    connection.execute(
                        """
                        UPDATE execution_attempt
                        SET scheduler_job_id = ?, body = ?
                        WHERE attempt_id = ?
                        """,
                        (
                            scheduler_job_id,
                            updated_attempt.model_dump_json(),
                            attempt_id,
                        ),
                    )
                except sqlite3.IntegrityError as exc:
                    raise LedgerConflict(
                        "scheduler job identifier already exists in this cluster"
                    ) from exc
                connection.execute(
                    "UPDATE submission_intent SET body = ? WHERE attempt_id = ?",
                    (updated.model_dump_json(), attempt_id),
                )
        finally:
            connection.close()
        return updated

    def _update_intent(
        self,
        intent: SubmissionIntent,
        *,
        lease_token: LeaseToken | None = None,
    ) -> None:
        connection = self._connect()
        try:
            with connection:
                self._require_lease(connection, lease_token)
                connection.execute(
                    "UPDATE submission_intent SET body = ? WHERE attempt_id = ?",
                    (intent.model_dump_json(), intent.attempt_id),
                )
        finally:
            connection.close()

    def record_cancellation_intent(
        self,
        attempt_id: str,
        reason: str,
        *,
        requested_task_ids: list[str],
        grouped_task_ids: list[str],
    ) -> CancellationIntent:
        self.get_attempt(attempt_id)
        collateral = sorted(set(grouped_task_ids) - set(requested_task_ids))
        now = datetime.now(UTC)
        candidate = CancellationIntent(
            attempt_id=attempt_id,
            reason=reason,
            requested_task_ids=sorted(set(requested_task_ids)),
            grouped_task_ids=sorted(set(grouped_task_ids)),
            collateral_task_ids=collateral,
            phase=CancellationPhase.REQUESTED,
            backend_message=None,
            created_at=now,
            updated_at=now,
        )
        connection = self._connect()
        try:
            with connection:
                existing = connection.execute(
                    "SELECT body FROM cancellation_intent WHERE attempt_id = ?",
                    (attempt_id,),
                ).fetchone()
                if existing is not None:
                    stored = CancellationIntent.model_validate_json(existing[0])
                    if (
                        stored.reason != candidate.reason
                        or stored.requested_task_ids != candidate.requested_task_ids
                        or stored.grouped_task_ids != candidate.grouped_task_ids
                    ):
                        raise LedgerConflict("cancellation intent already has different content")
                    return stored
                connection.execute(
                    "INSERT INTO cancellation_intent(attempt_id, body) VALUES (?, ?)",
                    (attempt_id, candidate.model_dump_json()),
                )
        finally:
            connection.close()
        return candidate

    def get_cancellation_intent(self, attempt_id: str) -> CancellationIntent:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT body FROM cancellation_intent WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise KeyError(attempt_id)
        return CancellationIntent.model_validate_json(row[0])

    def update_cancellation(
        self,
        attempt_id: str,
        phase: CancellationPhase,
        *,
        backend_message: str | None = None,
    ) -> CancellationIntent:
        intent = self.get_cancellation_intent(attempt_id)
        updated = intent.model_copy(
            update={
                "phase": phase,
                "backend_message": backend_message,
                "updated_at": datetime.now(UTC),
            }
        )
        connection = self._connect()
        try:
            with connection:
                connection.execute(
                    "UPDATE cancellation_intent SET body = ? WHERE attempt_id = ?",
                    (updated.model_dump_json(), attempt_id),
                )
        finally:
            connection.close()
        return updated

    def record_retry_source(
        self, previous_attempt_id: str, new_attempt_id: str, source: str
    ) -> None:
        connection = self._connect()
        try:
            with connection:
                connection.execute(
                    """
                    INSERT INTO execution_retry(new_attempt_id, previous_attempt_id, source)
                    VALUES (?, ?, ?)
                    """,
                    (new_attempt_id, previous_attempt_id, source),
                )
        except sqlite3.IntegrityError as exc:
            raise LedgerConflict("retry provenance already exists or is invalid") from exc
        finally:
            connection.close()

    def find_scheduler_job(self, cluster_id: str, scheduler_job_id: str) -> ExecutionAttempt:
        connection = self._connect()
        try:
            row = connection.execute(
                """
                SELECT body FROM execution_attempt
                WHERE cluster_id = ? AND scheduler_job_id = ?
                """,
                (cluster_id, scheduler_job_id),
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise KeyError((cluster_id, scheduler_job_id))
        return ExecutionAttempt.model_validate_json(row[0])

    def project_tasks(self, project_id: str) -> list[ExecutionTask]:
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT body FROM execution_task WHERE run_id = ?", (project_id,)
            ).fetchall()
        finally:
            connection.close()
        return [ExecutionTask.model_validate_json(body) for (body,) in rows]

    def occupied_slots(self, project_id: str) -> int:
        """Count project attempts, including the gap between submission intent and receipt."""
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT a.body, i.attempt_id FROM execution_attempt a "
                "JOIN execution_task t ON t.task_id=a.task_id "
                "LEFT JOIN submission_intent i ON i.attempt_id=a.attempt_id WHERE t.run_id=?",
                (project_id,),
            ).fetchall()
        finally:
            connection.close()
        terminal = {
            NormalizedExecutionState.FINISHED,
            NormalizedExecutionState.FAILED,
            NormalizedExecutionState.TERMINATED,
        }
        used = 0
        for body, intent in rows:
            attempt = ExecutionAttempt.model_validate_json(body)
            if attempt.normalized_state in terminal:
                continue
            if (
                attempt.normalized_state != NormalizedExecutionState.UNSUBMITTED
                or intent is not None
                or attempt.scheduler_job_id
            ):
                used += 1
        return used

    def attempts_for_task(self, task_id: str) -> list[ExecutionAttempt]:
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT body FROM execution_attempt WHERE task_id = ? ORDER BY rowid",
                (task_id,),
            ).fetchall()
        finally:
            connection.close()
        return [ExecutionAttempt.model_validate_json(row[0]) for row in rows]

    def record_retry(
        self, previous_attempt_id: str, retry: ExecutionAttempt
    ) -> ExecutionAttempt:
        previous = self.get_attempt(previous_attempt_id)
        if retry.task_id != previous.task_id:
            raise LedgerConflict("retry must belong to the same task")
        if retry.attempt_id == previous.attempt_id:
            raise LedgerConflict("retry must create a new attempt")
        if retry.retry_index != previous.retry_index + 1:
            raise LedgerConflict("retry_index must increment exactly once")
        return self.record_attempt(retry)

    def dependencies_finished(self, task_id: str) -> bool:
        task = self.get_task(task_id)
        for dependency in task.dependencies:
            attempts = self.attempts_for_task(dependency)
            if (
                not attempts
                or attempts[-1].normalized_state is not NormalizedExecutionState.FINISHED
            ):
                return False
        return True

    def acquire_lease(
        self,
        attempt_id: str,
        owner_id: str,
        *,
        now: datetime,
        expires_at: datetime,
    ) -> LeaseToken | None:
        self.get_attempt(attempt_id)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT owner_id, generation, expires_at FROM execution_lease WHERE attempt_id = ?",
                (attempt_id,),
            ).fetchone()
            can_acquire = (
                row is None
                or row[0] == owner_id
                or datetime.fromisoformat(row[2]) <= now
            )
            if can_acquire:
                generation = (int(row[1]) if row is not None else 0) + 1
                connection.execute(
                    """
                    INSERT INTO execution_lease(attempt_id, owner_id, generation, expires_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(attempt_id) DO UPDATE SET
                        owner_id = excluded.owner_id,
                        generation = excluded.generation,
                        expires_at = excluded.expires_at
                    """,
                    (attempt_id, owner_id, generation, expires_at.isoformat()),
                )
            connection.commit()
            if not can_acquire:
                return None
            return LeaseToken(
                attempt_id=attempt_id,
                owner_id=owner_id,
                generation=generation,
                expires_at=expires_at,
            )
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def renew_lease(
        self,
        token: LeaseToken,
        *,
        now: datetime,
        expires_at: datetime,
    ) -> bool:
        connection = self._connect()
        try:
            with connection:
                row = connection.execute(
                    "SELECT owner_id, generation, expires_at "
                    "FROM execution_lease WHERE attempt_id = ?",
                    (token.attempt_id,),
                ).fetchone()
                if (
                    row is None
                    or row[0] != token.owner_id
                    or int(row[1]) != token.generation
                    or datetime.fromisoformat(row[2]) <= now
                ):
                    return False
                connection.execute(
                    "UPDATE execution_lease SET expires_at = ? WHERE attempt_id = ?",
                    (expires_at.isoformat(), token.attempt_id),
                )
                return True
        finally:
            connection.close()

    def is_current_lease(self, token: LeaseToken) -> bool:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT owner_id, generation FROM execution_lease WHERE attempt_id = ?",
                (token.attempt_id,),
            ).fetchone()
        finally:
            connection.close()
        return bool(
            row is not None
            and row[0] == token.owner_id
            and int(row[1]) == token.generation
        )

    @staticmethod
    def _require_lease(
        connection: sqlite3.Connection,
        token: LeaseToken | None,
        *,
        now: datetime | None = None,
    ) -> None:
        if token is None:
            return
        row = connection.execute(
            "SELECT owner_id, generation, expires_at FROM execution_lease WHERE attempt_id = ?",
            (token.attempt_id,),
        ).fetchone()
        if (
            row is None
            or row[0] != token.owner_id
            or int(row[1]) != token.generation
        ):
            raise LedgerConflict("stale lease generation cannot mutate execution state")
        if now is not None and datetime.fromisoformat(row[2]) <= now:
            raise LedgerConflict("expired lease cannot mutate execution state")
