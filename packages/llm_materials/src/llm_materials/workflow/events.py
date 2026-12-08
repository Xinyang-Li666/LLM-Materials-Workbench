"""Hash-chained workflow events."""

from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import AwareDatetime, JsonValue

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract

from .approval import content_hash


class EventType(StrEnum):
    PROJECT_CREATED = "project_created"
    DESIGN_DRAFTED = "design_drafted"
    DESIGN_APPROVED = "design_approved"
    PLAN_DRAFTED = "plan_drafted"
    PLAN_APPROVED = "plan_approved"
    START_AUTHORIZED = "start_authorized"
    PREPARATION_STARTED = "preparation_started"
    SUBMISSION_PACKAGE_READY = "submission_package_ready"
    SUBMISSION_APPROVED = "submission_approved"
    SUBMISSION_AUTHORIZATION_REVOKED = "submission_authorization_revoked"
    EXECUTION_STARTED = "execution_started"
    EXECUTION_COMPLETED = "execution_completed"
    NEXT_STAGE_PREPARATION_STARTED = "next_stage_preparation_started"
    ANALYSIS_STARTED = "analysis_started"
    REASONING_STARTED = "reasoning_started"
    NEXT_ACTION_PROPOSED = "next_action_proposed"
    REPORTING_STARTED = "reporting_started"
    PROJECT_COMPLETED = "project_completed"
    PROJECT_FAILED = "project_failed"
    PROJECT_CANCELLED = "project_cancelled"
    PROJECT_ARCHIVED = "project_archived"


class WorkflowEvent(StrictContract):
    event_id: NonEmptyStr
    project_id: NonEmptyStr
    revision: int
    event_type: EventType
    occurred_at: AwareDatetime
    actor: NonEmptyStr
    payload: dict[str, JsonValue]
    previous_hash: Sha256Hex | None
    event_hash: Sha256Hex

    def expected_hash(self) -> str:
        return _calculate_event_hash(
            event_id=self.event_id,
            project_id=self.project_id,
            revision=self.revision,
            event_type=self.event_type,
            occurred_at=self.occurred_at,
            actor=self.actor,
            payload=self.payload,
            previous_hash=self.previous_hash,
        )


def _calculate_event_hash(
    *,
    event_id: str,
    project_id: str,
    revision: int,
    event_type: EventType,
    occurred_at: datetime,
    actor: str,
    payload: dict[str, JsonValue],
    previous_hash: str | None,
) -> str:
    return content_hash(
        {
            "event_id": event_id,
            "project_id": project_id,
            "revision": revision,
            "event_type": event_type.value,
            "occurred_at": occurred_at.isoformat(),
            "actor": actor,
            "payload": payload,
            "previous_hash": previous_hash,
        }
    )


def make_event(
    project_id: str,
    revision: int,
    event_type: EventType,
    actor: str,
    payload: dict[str, JsonValue],
    *,
    previous_hash: str | None = None,
    event_id: str | None = None,
    occurred_at: datetime | None = None,
) -> WorkflowEvent:
    timestamp = occurred_at or datetime.now(UTC)
    identifier = event_id or str(uuid4())
    digest = _calculate_event_hash(
        event_id=identifier,
        project_id=project_id,
        revision=revision,
        event_type=event_type,
        occurred_at=timestamp,
        actor=actor,
        payload=payload,
        previous_hash=previous_hash,
    )
    return WorkflowEvent(
        event_id=identifier,
        project_id=project_id,
        revision=revision,
        event_type=event_type,
        occurred_at=timestamp,
        actor=actor,
        payload=payload,
        previous_hash=previous_hash,
        event_hash=digest,
    )
