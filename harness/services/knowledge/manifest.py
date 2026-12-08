"""Append-only PDF ingest checkpoints. Real adapters are deferred to P1 and later."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import time
from typing import Literal, Self
from uuid import uuid4

from .chunking import ChunkingConfig, ParsedDocument
from .evidence import (
    EvidenceRef,
    KnowledgeError,
    _check_count,
    _check_sha256,
    _check_text,
    _fingerprint,
    _json,
    _resolve_under_root,
)
from .retrieval import KnowledgePage

IngestState = Literal["received", "parsed", "indexed", "curated", "formal"]
_STATES: tuple[IngestState, ...] = ("received", "parsed", "indexed", "curated", "formal")


@dataclass(frozen=True, slots=True)
class SourceMetadata:
    """Opaque source and license references with an optional DOI."""

    source_id: str
    license_ref: str
    doi: str | None = None

    def __post_init__(self) -> None:
        _check_text(self.source_id, "source ID")
        _check_text(self.license_ref, "license reference")
        if self.doi is not None:
            _check_text(self.doi, "DOI")


@dataclass(frozen=True, slots=True)
class IngestConfig:
    """Versioned parser and sanitized configuration identifiers for a processing run."""

    parser_version: str
    parser_config: str
    index_config: str
    chunking: ChunkingConfig

    def __post_init__(self) -> None:
        for value in (self.parser_version, self.parser_config, self.index_config):
            _check_text(value, "configuration identifier")

    @property
    def parse_fingerprint(self) -> str:
        """Digest the parser identity and configuration."""
        return _fingerprint([self.parser_version, self.parser_config])

    @property
    def index_fingerprint(self) -> str:
        """Digest the embedder/index configuration and chunking policy."""
        return _fingerprint([self.index_config, asdict(self.chunking)])


@dataclass(frozen=True, slots=True)
class IngestKey:
    """One processing revision of a PDF within a project."""

    project_id: str
    sha256: str
    revision: int

    def __post_init__(self) -> None:
        _check_text(self.project_id, "project ID")
        _check_sha256(self.sha256)
        _check_count(self.revision, "processing revision")

    def _params(self) -> tuple[str, str, int]:
        return self.project_id, self.sha256, self.revision


@dataclass(frozen=True, slots=True)
class IndexReceipt:
    """An adapter receipt for an index operation, including any truncation."""

    collection: str
    indexed_chunks: int
    truncated: bool = False

    def __post_init__(self) -> None:
        _check_text(self.collection, "collection")
        _check_count(self.indexed_chunks, "indexed chunk count", minimum=0)
        if type(self.truncated) is not bool:
            raise KnowledgeError("INVALID_PARAMETER", "invalid truncation flag")


@dataclass(frozen=True, slots=True)
class ManifestRecord:
    """One immutable successful checkpoint, carrying forward earlier output references."""

    key: IngestKey
    state: IngestState
    source: EvidenceRef
    metadata: SourceMetadata
    config: IngestConfig
    timestamp: datetime
    summary: str
    index_receipt: IndexReceipt | None = None
    knowledge_page: KnowledgePage | None = None
    publication_ref: EvidenceRef | None = None

    @property
    def parse_fingerprint(self) -> str:
        """Return the recorded parse configuration fingerprint."""
        return self.config.parse_fingerprint

    @property
    def index_fingerprint(self) -> str:
        """Return the recorded index configuration fingerprint."""
        return self.config.index_fingerprint

    def _payload(self) -> str:
        return _json(
            {
                **asdict(self),
                "timestamp": self.timestamp.isoformat(),
                "parse_fingerprint": self.parse_fingerprint,
                "index_fingerprint": self.index_fingerprint,
            }
        )

    @classmethod
    def _restore(cls, payload: str) -> Self:
        data = json.loads(payload)
        cfg = data.pop("config")
        config = IngestConfig(**{**cfg, "chunking": ChunkingConfig(**cfg["chunking"])})
        if (data.pop("parse_fingerprint"), data.pop("index_fingerprint")) != (
            config.parse_fingerprint,
            config.index_fingerprint,
        ):
            raise KnowledgeError("MANIFEST_MISMATCH", "configuration fingerprints differ")
        data["config"] = config
        data["key"] = IngestKey(**data["key"])
        data["source"] = EvidenceRef.from_dict(data["source"])
        data["metadata"] = SourceMetadata(**data["metadata"])
        data["timestamp"] = datetime.fromisoformat(data["timestamp"])
        if index := data["index_receipt"]:
            data["index_receipt"] = IndexReceipt(**index)
        if page := data["knowledge_page"]:
            page["evidence"] = tuple(EvidenceRef.from_dict(ref) for ref in page["evidence"])
            page.setdefault("project_id", data["key"].project_id)
            data["knowledge_page"] = KnowledgePage(**page)
        if publication := data["publication_ref"]:
            data["publication_ref"] = EvidenceRef.from_dict(publication)
        return cls(**data)


@dataclass(frozen=True, slots=True)
class StageFailure:
    """Sanitized failed adapter attempt that leaves the committed state unchanged."""

    stage: IngestState
    timestamp: datetime
    code: str


class IngestManifest:
    """Local SQLite ledger with append-only transitions and shared parse snapshots."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._path = _resolve_under_root(self.root, "knowledge/ingest-manifest.sqlite3")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._session() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS checkpoints (
                    project TEXT, digest TEXT, revision INTEGER,
                    step INTEGER, payload TEXT NOT NULL,
                    PRIMARY KEY (project, digest, revision, step)
                );
                CREATE TABLE IF NOT EXISTS snapshots (
                    project TEXT, digest TEXT, parser TEXT, payload TEXT NOT NULL,
                    PRIMARY KEY (project, digest, parser)
                );
                CREATE TABLE IF NOT EXISTS failures (
                    id INTEGER PRIMARY KEY, project TEXT, digest TEXT, revision INTEGER,
                    stage TEXT NOT NULL, timestamp TEXT NOT NULL, code TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS stage_leases (
                    project TEXT NOT NULL, digest TEXT NOT NULL, slot TEXT NOT NULL,
                    operation_id TEXT NOT NULL, token TEXT NOT NULL, expires REAL NOT NULL,
                    PRIMARY KEY (project, digest, slot)
                );
                CREATE TABLE IF NOT EXISTS active_revisions (
                    project TEXT NOT NULL, digest TEXT NOT NULL, revision INTEGER NOT NULL,
                    PRIMARY KEY (project, digest)
                );
            """)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path, timeout=30)

    @contextmanager
    def _session(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        try:
            with closing(self._connect()) as db, db:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
        except sqlite3.OperationalError:
            raise KnowledgeError("EVIDENCE_UNAVAILABLE", "ingest ledger is unavailable") from None

    def _write(self):
        return self._session(write=True)

    @staticmethod
    def _claim(db, key: IngestKey, slot: str, operation_id: str, lease_seconds: int) -> str | None:
        now = time()
        token = uuid4().hex
        result = db.execute(
            """
            INSERT INTO stage_leases VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (project, digest, slot) DO UPDATE SET
                operation_id=excluded.operation_id, token=excluded.token, expires=excluded.expires
            WHERE stage_leases.expires <= ?
            """,
            (key.project_id, key.sha256, slot, operation_id, token, now + lease_seconds, now),
        )
        return token if result.rowcount else None

    @staticmethod
    def _consume_claim(db, key: IngestKey, slot: str, operation_id: str, token: str) -> None:
        result = db.execute(
            "DELETE FROM stage_leases WHERE project=? AND digest=? AND slot=? "
            "AND operation_id=? AND token=? AND expires>?",
            (key.project_id, key.sha256, slot, operation_id, token, time()),
        )
        if not result.rowcount:
            raise KnowledgeError("RECONCILIATION_REQUIRED", "ingest stage lease expired or changed")

    @staticmethod
    def _received(db: sqlite3.Connection, project: str, digest: str) -> tuple[ManifestRecord, ...]:
        rows = db.execute(
            "SELECT payload FROM checkpoints WHERE project=? AND digest=? AND step=0 "
            "ORDER BY revision",
            (project, digest),
        )
        return tuple(ManifestRecord._restore(row[0]) for row in rows)

    @staticmethod
    def _append(db: sqlite3.Connection, record: ManifestRecord) -> None:
        db.execute(
            "INSERT INTO checkpoints VALUES (?, ?, ?, ?, ?)",
            (*record.key._params(), _STATES.index(record.state), record._payload()),
        )
        if record.state == "indexed":
            db.execute(
                "INSERT OR IGNORE INTO active_revisions "
                "SELECT project, digest, MIN(revision) FROM checkpoints "
                "WHERE project=? AND digest=? AND step=2 GROUP BY project, digest",
                (record.key.project_id, record.key.sha256),
            )

    @staticmethod
    def _latest(db: sqlite3.Connection, key: IngestKey) -> ManifestRecord:
        row = db.execute(
            "SELECT payload FROM checkpoints WHERE project=? AND digest=? AND revision=? "
            "ORDER BY step DESC LIMIT 1",
            key._params(),
        ).fetchone()
        if row is None:
            raise KnowledgeError("RESOURCE_NOT_FOUND", "ingest revision is missing")
        return ManifestRecord._restore(row[0])

    @staticmethod
    def _snapshot(db: sqlite3.Connection, record: ManifestRecord) -> ParsedDocument | None:
        row = db.execute(
            "SELECT payload FROM snapshots WHERE project=? AND digest=? AND parser=?",
            (record.key.project_id, record.key.sha256, record.parse_fingerprint),
        ).fetchone()
        return ParsedDocument.from_dict(json.loads(row[0])) if row else None

    @staticmethod
    def _save_snapshot(
        db: sqlite3.Connection,
        record: ManifestRecord,
        payload: str,
    ) -> None:
        db.execute(
            "INSERT INTO snapshots VALUES (?, ?, ?, ?)",
            (
                record.key.project_id,
                record.key.sha256,
                record.parse_fingerprint,
                payload,
            ),
        )

    @staticmethod
    def _record_failure(
        db: sqlite3.Connection,
        key: IngestKey,
        stage: IngestState,
        code: str,
    ) -> None:
        db.execute(
            "INSERT INTO failures(project, digest, revision, stage, timestamp, code) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (*key._params(), stage, datetime.now(UTC).isoformat(), code),
        )

    def latest(self, key: IngestKey) -> ManifestRecord:
        """Read the last committed checkpoint for the processing revision."""
        with self._session() as db:
            return self._latest(db, key)

    def activate(self, key: IngestKey) -> None:
        """Select an indexed revision for recall, keeping the previous revisions on disk."""
        with self._write() as db:
            if self._latest(db, key).index_receipt is None:
                raise KnowledgeError("STATE_VERSION_MISMATCH", "revision has not been indexed")
            db.execute(
                "INSERT INTO active_revisions VALUES (?, ?, ?) "
                "ON CONFLICT (project, digest) DO UPDATE SET revision=excluded.revision",
                key._params(),
            )

    def active_revision(self, project_id: str, sha256: str) -> int | None:
        """Find the selection, falling back to the first revision for legacy ledgers."""
        with self._session() as db:
            return db.execute(
                "SELECT COALESCE("
                "(SELECT revision FROM active_revisions WHERE project=? AND digest=?), "
                "(SELECT MIN(revision) FROM checkpoints WHERE project=? AND digest=? AND step=2))",
                (project_id, sha256, project_id, sha256),
            ).fetchone()[0]

    def history(self, key: IngestKey) -> tuple[ManifestRecord, ...]:
        """Read successful checkpoints in commit order."""
        with self._session() as db:
            rows = db.execute(
                "SELECT payload FROM checkpoints WHERE project=? AND digest=? AND revision=? "
                "ORDER BY step",
                key._params(),
            )
            return tuple(ManifestRecord._restore(row[0]) for row in rows)

    def parsed(self, key: IngestKey) -> ParsedDocument:
        """Load the committed shared parse output for index, wiki or extraction."""
        with self._session() as db:
            record = self._latest(db, key)
            snapshot = None if record.state == "received" else self._snapshot(db, record)
            if snapshot is None:
                raise KnowledgeError("EVIDENCE_UNAVAILABLE", "parse is not committed or is missing")
            return snapshot

    def failures(self, key: IngestKey) -> tuple[StageFailure, ...]:
        """Read failed adapter attempts independently of committed checkpoints."""
        with self._session() as db:
            rows = db.execute(
                "SELECT stage, timestamp, code FROM failures "
                "WHERE project=? AND digest=? AND revision=? ORDER BY id",
                key._params(),
            )
            return tuple(StageFailure(s, datetime.fromisoformat(t), c) for s, t, c in rows)
