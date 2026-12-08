"""Local project-memory contracts and SQLite fixture. Real adapters are deferred to P1 and later."""

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Literal, Protocol, Self
from uuid import uuid4

from .evidence import EvidenceRef, KnowledgeError, _check_count, _check_text, _fingerprint, _json
from .retrieval import RecallHit, RetrievalNeed

MemorySource = Literal["conversation", "decision", "report", "expert", "failure"]
MemoryTier = Literal["event", "session", "day", "period"]
_SOURCES = ("conversation", "decision", "report", "expert", "failure")
_TIERS = ("event", "session", "day", "period")


def _time(value: datetime) -> str:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise KnowledgeError("INVALID_PARAMETER", "expected a timezone-aware event time")
    return value.astimezone(UTC).isoformat(timespec="microseconds")


@dataclass(frozen=True, slots=True)
class MemoryEvent:
    """An immutable event revision, with an original reference and optional merge provenance."""

    project_id: str
    event_id: str
    lineage_id: str
    occurred_at: datetime
    source: MemorySource
    text: str
    original_ref: EvidenceRef
    revision: int = 1
    revision_of: str | None = None
    merged_from: tuple[str, ...] = ()
    tier: MemoryTier = "event"
    window_start: datetime | None = None
    window_end: datetime | None = None

    def __post_init__(self) -> None:
        for value in (self.project_id, self.event_id, self.lineage_id, self.text):
            _check_text(value, "event field")
        occurred = _time(self.occurred_at)
        if self.tier not in _TIERS:
            raise KnowledgeError("INVALID_PARAMETER", "invalid event tier")
        if self.tier == "event" and self.window_start is None and self.window_end is None:
            object.__setattr__(self, "window_start", self.occurred_at)
            object.__setattr__(self, "window_end", self.occurred_at)
        if not _time(self.window_start) <= _time(self.window_end) <= occurred:
            raise KnowledgeError("INVALID_PARAMETER", "invalid event time window")
        _check_count(self.revision, "event revision")
        if self.source not in _SOURCES or not isinstance(self.original_ref, EvidenceRef):
            raise KnowledgeError("INVALID_PARAMETER", "invalid event source or reference")
        if self.revision != 1 or self.revision_of is not None:
            _check_text(self.revision_of, "predecessor event ID")
            if self.revision == 1 or self.revision_of == self.event_id:
                raise KnowledgeError("INVALID_PARAMETER", "invalid revision predecessor")
        for event_id in self.merged_from:
            _check_text(event_id, "merge source event ID")
        if self.event_id in self.merged_from or len(set(self.merged_from)) != len(self.merged_from):
            raise KnowledgeError("INVALID_PARAMETER", "invalid merge references")

    def _data(self) -> dict[str, object]:
        return {
            **asdict(self),
            "occurred_at": _time(self.occurred_at),
            "window_start": _time(self.window_start),
            "window_end": _time(self.window_end),
            "original_ref": self.original_ref.to_dict(),
        }

    @classmethod
    def _restore(cls, payload: str) -> Self:
        data = json.loads(payload)
        if "thread_id" in data:
            data["lineage_id"] = data.pop("thread_id")
        for field in ("window_start", "window_end"):
            if field in data:
                data[field] = datetime.fromisoformat(data[field])
        return cls(
            **{
                **data,
                "occurred_at": datetime.fromisoformat(data["occurred_at"]),
                "original_ref": EvidenceRef.from_dict(data["original_ref"]),
                "merged_from": tuple(data["merged_from"]),
            }
        )


@dataclass(frozen=True, slots=True)
class MemoryImportEntry:
    """Manifest identity, event timestamp, revision link and canonical event digest."""

    project_id: str
    event_id: str
    occurred_at: datetime
    revision: int
    revision_of: str | None
    sha256: str

    @classmethod
    def from_event(cls, event: MemoryEvent) -> Self:
        """Create the manifest entry for an exported event."""
        return cls(
            event.project_id,
            event.event_id,
            event.occurred_at,
            event.revision,
            event.revision_of,
            _fingerprint(event._data()),
        )

    def _matches(self, event: MemoryEvent) -> bool:
        current = self.from_event(event)
        if self == current:
            return True
        # Earlier exports hashed point events with the original thread field.
        if event.tier != "event" or not (
            event.window_start == event.window_end == event.occurred_at
        ):
            return False
        legacy = event._data()
        legacy["thread_id"] = legacy.pop("lineage_id")
        for field in ("tier", "window_start", "window_end"):
            del legacy[field]
        return self == replace(current, sha256=_fingerprint(legacy))


@dataclass(frozen=True, slots=True)
class MemoryQuery:
    """Scope by project, source and time, returning current revisions as of the requested time."""

    project_id: str
    text: str
    source: MemorySource | None = None
    since: datetime | None = None
    as_of: datetime | None = None
    limit: int = 10

    def __post_init__(self) -> None:
        _check_text(self.project_id, "project ID")
        _check_text(self.text, "recall query")
        _check_count(self.limit, "recall limit")
        if self.source is not None and self.source not in _SOURCES:
            raise KnowledgeError("INVALID_PARAMETER", "invalid recall source")
        if self.since is not None:
            _time(self.since)
        if self.as_of is not None:
            _time(self.as_of)
        if (
            self.since is not None
            and self.as_of is not None
            and _time(self.since) > _time(self.as_of)
        ):
            raise KnowledgeError("INVALID_PARAMETER", "invalid recall time range")


@dataclass(frozen=True, slots=True)
class MemoryRecallReceipt:
    """An auditable recall with the exact returned event revisions in rank order."""

    recall_id: str
    project_id: str
    timestamp: datetime
    query_fingerprint: str
    events: tuple[MemoryEvent, ...]
    source_refs: tuple[tuple[EvidenceRef, ...], ...] = ()


class MemoryStore(Protocol):
    """TiMem persistence seam for offline events, recall and historical import."""

    def write(self, event: MemoryEvent) -> MemoryEvent:
        """Append an event or replay the committed event with the same identity."""
        ...

    def merge(self, event: MemoryEvent) -> MemoryEvent:
        """Append a merged event while preserving its source event references."""
        ...

    def recall(self, query: MemoryQuery) -> MemoryRecallReceipt:
        """Recall current revisions subject to the temporal and source scope."""
        ...

    def recall_receipt(self, project_id: str, recall_id: str) -> MemoryRecallReceipt | None:
        """Read a committed recall in the specified project."""
        ...

    def history(self, project_id: str, lineage_id: str) -> tuple[MemoryEvent, ...]:
        """Read all revisions in a project lineage in event order."""
        ...

    def import_history(
        self,
        project_id: str,
        events: Sequence[MemoryEvent],
        manifest: Sequence[MemoryImportEntry],
    ) -> tuple[MemoryEvent, ...]:
        """Verify and atomically import the complete historical manifest."""
        ...


class TiMemAdapter:
    """Normalize project-memory recall for the layered evidence retriever."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    def search(self, need: RetrievalNeed) -> tuple[RecallHit, ...]:
        """Return bounded memory hits backed by original event references."""
        receipt = self._store.recall(
            MemoryQuery(
                need.project_id,
                need.query,
                source=need.source,
                since=need.since,
                as_of=need.as_of,
                limit=need.limit,
            )
        )
        return tuple(
            RecallHit(
                "memory",
                event.original_ref,
                project_id=event.project_id,
                hit_source=event.source,
                source_refs=refs,
            )
            for event, refs in zip(receipt.events, receipt.source_refs, strict=True)
        )


class SQLiteMemory:
    """SQLite fixture for offline writes, append-only revisions and deterministic text recall."""

    def __init__(self, path: Path) -> None:
        self._path = path.resolve()
        with closing(self._connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS events (
                    project TEXT NOT NULL, event_id TEXT NOT NULL, thread TEXT NOT NULL,
                    occurred TEXT NOT NULL, revision INTEGER NOT NULL, predecessor TEXT,
                    source TEXT NOT NULL, searchable TEXT NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY(project, event_id), UNIQUE(project, thread, revision)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS event_successor ON events(project, predecessor);
                CREATE INDEX IF NOT EXISTS event_time ON events(project, occurred);
                CREATE TABLE IF NOT EXISTS recalls (
                    project TEXT NOT NULL, recall_id TEXT NOT NULL, timestamp TEXT NOT NULL,
                    query_digest TEXT NOT NULL, event_ids TEXT NOT NULL,
                    PRIMARY KEY(project, recall_id)
                );
            """)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path, timeout=30)

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def _get(db: sqlite3.Connection, project_id: str, event_id: str) -> MemoryEvent | None:
        row = db.execute(
            "SELECT payload FROM events WHERE project=? AND event_id=?",
            (project_id, event_id),
        ).fetchone()
        return MemoryEvent._restore(row[0]) if row else None

    def _append(self, db: sqlite3.Connection, event: MemoryEvent) -> MemoryEvent:
        existing = self._get(db, event.project_id, event.event_id)
        if existing is not None:
            if existing._data() != event._data():
                raise KnowledgeError("ACTION_CONFLICT", "event identity has different content")
            return existing
        if event.revision_of is not None:
            predecessor = self._get(db, event.project_id, event.revision_of)
            if predecessor is None:
                raise KnowledgeError("RESOURCE_NOT_FOUND", "revision predecessor is missing")
            if (
                predecessor.lineage_id != event.lineage_id
                or predecessor.revision + 1 != event.revision
                or _time(predecessor.occurred_at) > _time(event.occurred_at)
            ):
                raise KnowledgeError("STATE_VERSION_MISMATCH", "invalid event revision chain")
        for event_id in event.merged_from:
            original = self._get(db, event.project_id, event_id)
            if original is None:
                raise KnowledgeError("RESOURCE_NOT_FOUND", "merge source event is missing")
            if _time(original.occurred_at) > _time(event.occurred_at):
                raise KnowledgeError("STATE_VERSION_MISMATCH", "merge predates a source event")
            if event.tier != "event" and (
                _time(event.window_start) > _time(original.window_start)
                or _time(event.window_end) < _time(original.window_end)
            ):
                raise KnowledgeError(
                    "STATE_VERSION_MISMATCH", "merge window excludes a source event"
                )
        try:
            db.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    event.project_id,
                    event.event_id,
                    event.lineage_id,
                    _time(event.occurred_at),
                    event.revision,
                    event.revision_of,
                    event.source,
                    event.text.casefold(),
                    _json(event._data()),
                ),
            )
        except sqlite3.IntegrityError:
            raise KnowledgeError(
                "STATE_VERSION_MISMATCH", "lineage revision already exists"
            ) from None
        return event

    def _source_refs(self, db: sqlite3.Connection, event: MemoryEvent) -> tuple[EvidenceRef, ...]:
        refs: dict[EvidenceRef, None] = {}
        pending = [event]
        visited = set()
        while pending:
            current = pending.pop()
            if current.event_id in visited:
                continue
            visited.add(current.event_id)
            for event_id in current.merged_from:
                source = self._get(db, event.project_id, event_id)
                if source is None:
                    raise KnowledgeError("EVIDENCE_UNAVAILABLE", "memory merge source is missing")
                refs[source.original_ref] = None
                pending.append(source)
            if current.revision_of is not None:
                previous = self._get(db, event.project_id, current.revision_of)
                if previous is None:
                    raise KnowledgeError("EVIDENCE_UNAVAILABLE", "memory predecessor is missing")
                pending.append(previous)
        return tuple(refs) or (event.original_ref,)

    def write(self, event: MemoryEvent) -> MemoryEvent:
        """Commit an event after checking its revision and source links."""
        with self._write() as db:
            return self._append(db, event)

    def merge(self, event: MemoryEvent) -> MemoryEvent:
        """Commit a caller-curated merge with at least one explicit source event."""
        if not event.merged_from:
            raise KnowledgeError("INVALID_PARAMETER", "merge requires source event IDs")
        return self.write(event)

    def recall(self, query: MemoryQuery) -> MemoryRecallReceipt:
        """Commit a receipt for bounded, case-insensitive text recall with no network."""
        since = _time(query.since) if query.since is not None else None
        cutoff = _time(query.as_of) if query.as_of is not None else None
        text = query.text.casefold()
        digest = _fingerprint([query.project_id, text, query.source, since, cutoff, query.limit])
        with self._write() as db:
            rows = db.execute(
                """
                WITH covered AS (
                    SELECT source.value AS event_id
                    FROM events AS aggregate
                    CROSS JOIN json_each(aggregate.payload, '$.merged_from') AS source
                    WHERE aggregate.project=:project
                      AND (:cutoff IS NULL OR aggregate.occurred <= :cutoff)
                )
                SELECT e.payload FROM events e
                WHERE e.project = :project
                  AND (:cutoff IS NULL OR e.occurred <= :cutoff)
                  AND (:since IS NULL OR
                       COALESCE(json_extract(e.payload, '$.window_end'), e.occurred) >= :since)
                  AND (:source IS NULL OR e.source = :source)
                  AND instr(e.searchable, :query) > 0
                  AND e.event_id NOT IN (SELECT event_id FROM covered)
                  AND NOT EXISTS (
                      SELECT 1 FROM events n WHERE n.project = e.project
                      AND n.predecessor = e.event_id AND (:cutoff IS NULL OR n.occurred <= :cutoff)
                  )
                ORDER BY e.occurred DESC, e.revision DESC, e.event_id LIMIT :limit
                """,
                dict(
                    project=query.project_id,
                    cutoff=cutoff,
                    since=since,
                    source=query.source,
                    query=text,
                    limit=query.limit,
                ),
            )
            events = tuple(MemoryEvent._restore(row[0]) for row in rows)
            receipt = MemoryRecallReceipt(
                uuid4().hex,
                query.project_id,
                datetime.now(UTC),
                digest,
                events,
                tuple(self._source_refs(db, event) for event in events),
            )
            db.execute(
                "INSERT INTO recalls VALUES (?, ?, ?, ?, ?)",
                (
                    query.project_id,
                    receipt.recall_id,
                    _time(receipt.timestamp),
                    digest,
                    _json([event.event_id for event in events]),
                ),
            )
            return receipt

    def recall_receipt(self, project_id: str, recall_id: str) -> MemoryRecallReceipt | None:
        """Read a prior recall while retaining its original match order and versions."""
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT timestamp, query_digest, event_ids FROM recalls "
                "WHERE project=? AND recall_id=?",
                (project_id, recall_id),
            ).fetchone()
            if row is None:
                return None
            events = []
            for event_id in json.loads(row[2]):
                event = self._get(db, project_id, event_id)
                if event is None:
                    raise KnowledgeError("EVIDENCE_UNAVAILABLE", "recalled event is missing")
                events.append(event)
            return MemoryRecallReceipt(
                recall_id,
                project_id,
                datetime.fromisoformat(row[0]),
                row[1],
                tuple(events),
                tuple(self._source_refs(db, event) for event in events),
            )

    def history(self, project_id: str, lineage_id: str) -> tuple[MemoryEvent, ...]:
        """List the timeline for this lineage, including superseded versions."""
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT payload FROM events WHERE project=? AND thread=? "
                "ORDER BY occurred, revision",
                (project_id, lineage_id),
            )
            return tuple(MemoryEvent._restore(row[0]) for row in rows)

    def import_history(
        self,
        project_id: str,
        events: Sequence[MemoryEvent],
        manifest: Sequence[MemoryImportEntry],
    ) -> tuple[MemoryEvent, ...]:
        """Verify identities and digests, then import atomically in dependency order."""
        _check_text(project_id, "project ID")
        supplied = {event.event_id: event for event in events}
        expected = {entry.event_id: entry for entry in manifest}
        if (
            len(supplied) != len(events)
            or len(expected) != len(manifest)
            or expected.keys() != supplied.keys()
            or any(
                event.project_id != project_id or not expected[event.event_id]._matches(event)
                for event in events
            )
        ):
            raise KnowledgeError("MANIFEST_MISMATCH", "history import manifest differs")
        ordered = sorted(
            events, key=lambda event: (_time(event.occurred_at), event.revision, event.event_id)
        )
        graph = TopologicalSorter(
            {
                event.event_id: tuple(
                    ref for ref in (event.revision_of, *event.merged_from) if ref in supplied
                )
                for event in ordered
            }
        )
        try:
            order = tuple(graph.static_order())
        except CycleError:
            raise KnowledgeError(
                "MANIFEST_MISMATCH", "history import has cyclic event links"
            ) from None
        with self._write() as db:
            committed = {event_id: self._append(db, supplied[event_id]) for event_id in order}
            return tuple(committed[event.event_id] for event in ordered)
