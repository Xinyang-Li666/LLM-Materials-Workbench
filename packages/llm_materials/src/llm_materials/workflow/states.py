"""Deterministic state fold for the authoritative event stream."""

from enum import StrEnum

from pydantic import AwareDatetime

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract

from .events import EventType, WorkflowEvent


class WorkflowPhase(StrEnum):
    DRAFT = "draft"
    DESIGN_REVIEW = "design_review"
    DESIGN_APPROVED = "design_approved"
    PLAN_REVIEW = "plan_review"
    PLAN_APPROVED = "plan_approved"
    READY = "ready"
    PREPARING = "preparing"
    SUBMISSION_REVIEW = "submission_review"
    READY_TO_SUBMIT = "ready_to_submit"
    EXECUTING = "executing"
    EXECUTION_COMPLETED = "execution_completed"
    ANALYZING = "analyzing"
    REASONING = "reasoning"
    REPORTING = "reporting"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    ARCHIVED = "archived"


class ProjectState(StrictContract):
    project_id: NonEmptyStr
    revision: int
    phase: WorkflowPhase
    last_event_hash: Sha256Hex
    archived_at: AwareDatetime | None = None


class InvalidTransition(RuntimeError):
    """Raised when the event stream contains an illegal phase transition."""


TRANSITIONS: dict[tuple[WorkflowPhase | None, EventType], WorkflowPhase] = {
    (None, EventType.PROJECT_CREATED): WorkflowPhase.DRAFT,
    (WorkflowPhase.DRAFT, EventType.DESIGN_DRAFTED): WorkflowPhase.DESIGN_REVIEW,
    (WorkflowPhase.DESIGN_REVIEW, EventType.DESIGN_DRAFTED): WorkflowPhase.DESIGN_REVIEW,
    (WorkflowPhase.DESIGN_APPROVED, EventType.DESIGN_DRAFTED): WorkflowPhase.DESIGN_REVIEW,
    (WorkflowPhase.PLAN_REVIEW, EventType.DESIGN_DRAFTED): WorkflowPhase.DESIGN_REVIEW,
    (WorkflowPhase.PLAN_APPROVED, EventType.DESIGN_DRAFTED): WorkflowPhase.DESIGN_REVIEW,
    (WorkflowPhase.READY, EventType.DESIGN_DRAFTED): WorkflowPhase.DESIGN_REVIEW,
    (WorkflowPhase.DESIGN_REVIEW, EventType.DESIGN_APPROVED): WorkflowPhase.DESIGN_APPROVED,
    (WorkflowPhase.DRAFT, EventType.DESIGN_APPROVED): WorkflowPhase.DESIGN_APPROVED,
    (WorkflowPhase.DESIGN_APPROVED, EventType.PLAN_DRAFTED): WorkflowPhase.PLAN_REVIEW,
    (WorkflowPhase.PLAN_APPROVED, EventType.PLAN_DRAFTED): WorkflowPhase.PLAN_REVIEW,
    (WorkflowPhase.READY, EventType.PLAN_DRAFTED): WorkflowPhase.PLAN_REVIEW,
    (WorkflowPhase.SUBMISSION_REVIEW, EventType.PLAN_DRAFTED): WorkflowPhase.PLAN_REVIEW,
    (WorkflowPhase.EXECUTION_COMPLETED, EventType.DESIGN_DRAFTED): WorkflowPhase.DESIGN_REVIEW,
    (WorkflowPhase.EXECUTION_COMPLETED, EventType.PLAN_DRAFTED): WorkflowPhase.PLAN_REVIEW,
    (WorkflowPhase.PLAN_REVIEW, EventType.PLAN_APPROVED): WorkflowPhase.PLAN_APPROVED,
    (WorkflowPhase.DESIGN_APPROVED, EventType.PLAN_APPROVED): WorkflowPhase.PLAN_APPROVED,
    (WorkflowPhase.PLAN_APPROVED, EventType.START_AUTHORIZED): WorkflowPhase.READY,
    (WorkflowPhase.READY, EventType.PREPARATION_STARTED): WorkflowPhase.PREPARING,
    (
        WorkflowPhase.PREPARING,
        EventType.SUBMISSION_PACKAGE_READY,
    ): WorkflowPhase.SUBMISSION_REVIEW,
    (
        WorkflowPhase.SUBMISSION_REVIEW,
        EventType.SUBMISSION_APPROVED,
    ): WorkflowPhase.READY_TO_SUBMIT,
    (WorkflowPhase.READY_TO_SUBMIT, EventType.EXECUTION_STARTED): WorkflowPhase.EXECUTING,
    (
        WorkflowPhase.READY_TO_SUBMIT,
        EventType.SUBMISSION_AUTHORIZATION_REVOKED,
    ): WorkflowPhase.SUBMISSION_REVIEW,
    (WorkflowPhase.PREPARING, EventType.EXECUTION_STARTED): WorkflowPhase.EXECUTING,
    (WorkflowPhase.EXECUTING, EventType.EXECUTION_COMPLETED): WorkflowPhase.EXECUTION_COMPLETED,
    (
        WorkflowPhase.EXECUTION_COMPLETED,
        EventType.NEXT_STAGE_PREPARATION_STARTED,
    ): WorkflowPhase.PREPARING,
    (WorkflowPhase.EXECUTING, EventType.ANALYSIS_STARTED): WorkflowPhase.ANALYZING,
    (WorkflowPhase.EXECUTION_COMPLETED, EventType.ANALYSIS_STARTED): WorkflowPhase.ANALYZING,
    (WorkflowPhase.ANALYZING, EventType.REASONING_STARTED): WorkflowPhase.REASONING,
    (WorkflowPhase.REASONING, EventType.NEXT_ACTION_PROPOSED): WorkflowPhase.REASONING,
    (WorkflowPhase.ANALYZING, EventType.REPORTING_STARTED): WorkflowPhase.REPORTING,
    (WorkflowPhase.REASONING, EventType.REPORTING_STARTED): WorkflowPhase.REPORTING,
    (WorkflowPhase.REPORTING, EventType.PROJECT_COMPLETED): WorkflowPhase.COMPLETED,
}

TERMINAL_PHASES = {WorkflowPhase.COMPLETED, WorkflowPhase.FAILED, WorkflowPhase.CANCELLED}


def fold_events(events: list[WorkflowEvent]) -> ProjectState:
    if not events:
        raise InvalidTransition("cannot fold an empty event stream")
    phase: WorkflowPhase | None = None
    project_id = events[0].project_id
    for pos, event in enumerate(events):
        if phase is WorkflowPhase.DESIGN_REVIEW and event.event_type is EventType.DESIGN_DRAFTED:
            prior = events[pos-1].payload
            ref = prior.get("pending_approval") or prior
            if (event.payload.get("replaces") != {k:ref.get(k) for k in ("artifact_version","artifact_hash")}
                    or event.payload.get("artifact_type") != "design"
                    or event.payload.get("artifact_version",0) <= ref.get("artifact_version",0)
                    or event.payload.get("artifact_hash") == ref.get("artifact_hash")):
                raise InvalidTransition("pending design replacement mismatch")
        if event.project_id != project_id:
            raise InvalidTransition("one state fold cannot contain multiple projects")
        if phase is WorkflowPhase.ARCHIVED:
            raise InvalidTransition("archived project cannot accept more events")
        if event.event_type is EventType.PROJECT_ARCHIVED:
            if phase is None:
                raise InvalidTransition("project cannot be archived before it is created")
            phase = WorkflowPhase.ARCHIVED
            continue
        if phase in TERMINAL_PHASES:
            raise InvalidTransition(f"terminal phase {phase} cannot accept more events")
        if event.event_type is EventType.PROJECT_FAILED:
            if phase is None:
                raise InvalidTransition("project cannot fail before it is created")
            phase = WorkflowPhase.FAILED
            continue
        if event.event_type is EventType.PROJECT_CANCELLED:
            if phase is None:
                raise InvalidTransition("project cannot be cancelled before it is created")
            phase = WorkflowPhase.CANCELLED
            continue
        try:
            phase = TRANSITIONS[(phase, event.event_type)]
        except KeyError as exc:
            raise InvalidTransition(
                f"event {event.event_type.value} is invalid from phase {phase}"
            ) from exc
    assert phase is not None
    last = events[-1]
    return ProjectState(
        project_id=project_id,
        revision=last.revision,
        phase=phase,
        last_event_hash=last.event_hash,
        archived_at=last.occurred_at if phase is WorkflowPhase.ARCHIVED else None,
    )
