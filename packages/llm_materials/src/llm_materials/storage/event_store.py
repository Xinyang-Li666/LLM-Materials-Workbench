"""Append-only JSONL event store with chain and checksum validation."""

import json
import os
from threading import RLock

from pydantic import ValidationError

from llm_materials.workflow.events import EventType, WorkflowEvent
from llm_materials.workflow.states import InvalidTransition, fold_events

from .layout import StorageLayout
from .locking import project_lock


class EventStoreError(RuntimeError):
    pass


class EventStoreRevisionConflict(EventStoreError):
    pass


class CorruptEventLog(EventStoreError):
    pass


class EventStore:
    def __init__(self, layout: StorageLayout) -> None:
        self.layout = layout
        self._lock = RLock()

    def append(self, event: WorkflowEvent, expected_revision: int) -> int:
        with self._lock, project_lock(self.layout.project_dir(event.project_id)):
            events = self.read(event.project_id)
            for existing in events:
                if existing.event_id == event.event_id:
                    if existing != event:
                        raise CorruptEventLog("duplicate event_id has different content")
                    return existing.revision

            current_revision = events[-1].revision if events else 0
            if expected_revision != current_revision:
                raise EventStoreRevisionConflict(
                    f"expected revision {expected_revision}, current revision is {current_revision}"
                )
            if event.revision != current_revision + 1:
                raise EventStoreRevisionConflict("event revision must be current revision plus one")
            expected_previous = events[-1].event_hash if events else None
            if event.previous_hash != expected_previous:
                raise CorruptEventLog("event previous_hash does not match the current chain")
            if event.event_hash != event.expected_hash():
                raise CorruptEventLog("event checksum is invalid")

            if events and events[-1].event_type is EventType.PROJECT_ARCHIVED:
                raise InvalidTransition("archived project cannot accept more events")
            if event.event_type is EventType.PROJECT_ARCHIVED:
                fold_events([*events, event])

            path = self.layout.events_file(event.project_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(event.model_dump_json())
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            return event.revision

    def read(self, project_id: str, after_revision: int = 0) -> list[WorkflowEvent]:
        path = self.layout.events_file(project_id)
        if not path.exists():
            return []
        return self.validated_events(project_id, path.read_bytes(), after_revision)

    @staticmethod
    def validated_events(project_id: str, raw: bytes, after_revision: int = 0) -> list[WorkflowEvent]:
        """Validate already-pinned bytes under the same chain rules as the native log."""
        if raw and not raw.endswith(b"\n"):
            raise CorruptEventLog("event log has a damaged tail record")

        events: list[WorkflowEvent] = []
        seen_ids: set[str] = set()
        previous_hash: str | None = None
        for line_number, raw_line in enumerate(raw.splitlines(), start=1):
            try:
                value = json.loads(raw_line)
                event = WorkflowEvent.model_validate(value)
            except (json.JSONDecodeError, UnicodeDecodeError, ValidationError) as exc:
                raise CorruptEventLog(f"invalid event record at line {line_number}") from exc
            if event.project_id != project_id:
                raise CorruptEventLog(f"wrong project_id at line {line_number}")
            if event.revision != line_number:
                raise CorruptEventLog(f"non-contiguous revision at line {line_number}")
            if event.event_id in seen_ids:
                raise CorruptEventLog(f"duplicate event_id at line {line_number}")
            if event.previous_hash != previous_hash:
                raise CorruptEventLog(f"broken hash chain at line {line_number}")
            if event.event_hash != event.expected_hash():
                raise CorruptEventLog(f"checksum mismatch at line {line_number}")
            events.append(event)
            seen_ids.add(event.event_id)
            previous_hash = event.event_hash
        return [event for event in events if event.revision > after_revision]
