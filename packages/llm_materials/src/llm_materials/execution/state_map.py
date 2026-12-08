"""Conservative mapping from backend states to workflow states."""

from dataclasses import dataclass

from .models import NormalizedExecutionState


@dataclass(frozen=True)
class StateMapping:
    raw_state: str
    normalized_state: NormalizedExecutionState
    retry_allowed: bool


_MAPPING: dict[str, tuple[NormalizedExecutionState, bool]] = {
    "unsubmitted": (NormalizedExecutionState.UNSUBMITTED, False),
    "submission_uncertain": (NormalizedExecutionState.SUBMISSION_UNCERTAIN, False),
    "waiting": (NormalizedExecutionState.WAITING, False),
    "pending": (NormalizedExecutionState.WAITING, False),
    "running": (NormalizedExecutionState.RUNNING, False),
    "completing": (NormalizedExecutionState.COMPLETING, False),
    "finished": (NormalizedExecutionState.FINISHED, False),
    "completed": (NormalizedExecutionState.FINISHED, False),
    "failed": (NormalizedExecutionState.FAILED, True),
    "terminated": (NormalizedExecutionState.TERMINATED, True),
    "cancelled": (NormalizedExecutionState.TERMINATED, False),
    "canceled": (NormalizedExecutionState.TERMINATED, False),
    "unknown": (NormalizedExecutionState.NEEDS_ATTENTION, False),
}


def map_dispatcher_state(raw_state: object) -> StateMapping:
    name = getattr(raw_state, "name", None)
    raw = str(name if isinstance(name, str) else raw_state)
    normalized, retry_allowed = _MAPPING.get(
        raw.lower(), (NormalizedExecutionState.NEEDS_ATTENTION, False)
    )
    return StateMapping(raw, normalized, retry_allowed)
