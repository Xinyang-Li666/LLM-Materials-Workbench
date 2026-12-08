"""Curate explicit conclusions against versioned parse snapshots."""

import json
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from difflib import unified_diff
from pathlib import Path, PureWindowsPath
from typing import Protocol

from .chunking import ParsedDocument
from .evidence import EvidenceRef, KnowledgeError, _check_count, _check_text, _fingerprint, _json
from .ingest import StageOperation
from .retrieval import ConfirmationLayer, KnowledgePage, RetrievalNeed


def suggest_conclusions(
    document: ParsedDocument,
) -> tuple[tuple[str, tuple[EvidenceRef, ...]], ...]:
    """Offline semantic merge stub. Suggestions require a future extractor."""
    return ()


@dataclass(frozen=True, slots=True)
class PageRevision:
    page: KnowledgePage
    source_fingerprint: str
    confirmation_ref: str | None = None

    def _content(self) -> dict:
        return {
            "conclusion": self.page.conclusion,
            "evidence": [ref.to_dict() for ref in self.page.evidence],
            "source_fingerprint": self.source_fingerprint,
        }

    @property
    def content_sha256(self) -> str:
        """Bind a confirmation to the exact project, page version and source snapshot."""
        p = self.page
        return _fingerprint([p.project_id, p.page_id, p.version, self._content()])


class KnowledgePageStore(ConfirmationLayer, Protocol):
    """Versioned page backend. The SciCrucible adapter can use bounded probe/expand for search."""

    def draft(
        self,
        project_id: str,
        page_id: str,
        document: ParsedDocument,
        conclusion: str,
        evidence: Sequence[EvidenceRef],
    ) -> PageRevision: ...

    def get(self, project_id: str, page_id: str, version: int) -> PageRevision: ...

    def current(self, project_id: str, page_id: str) -> PageRevision | None: ...

    def confirm(self, draft: PageRevision, confirmation_ref: str) -> PageRevision: ...

    def archive(self, confirmed: PageRevision) -> PageRevision: ...


class SQLiteKnowledgePages:
    """Offline wiki backend with immutable content and transactional state transitions."""

    def __init__(self, path: Path) -> None:
        self._path = path.resolve()
        with self._session() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS knowledge_pages (
                    project TEXT NOT NULL, page_id TEXT NOT NULL, version INTEGER NOT NULL,
                    status TEXT NOT NULL, confirmation_ref TEXT, searchable TEXT NOT NULL,
                    content TEXT NOT NULL, PRIMARY KEY(project, page_id, version)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS confirmed_knowledge_page
                ON knowledge_pages(project, page_id) WHERE status = 'confirmed';
            """)

    @contextmanager
    def _session(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self._path)) as db, db:
            db.row_factory = sqlite3.Row
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def _revision(row: sqlite3.Row) -> PageRevision:
        data = json.loads(row["content"])
        return PageRevision(
            KnowledgePage(
                row["page_id"],
                row["version"],
                row["status"],
                tuple(EvidenceRef.from_dict(ref) for ref in data["evidence"]),
                data["conclusion"],
                project_id=row["project"],
            ),
            data["source_fingerprint"],
            row["confirmation_ref"],
        )

    @classmethod
    def _get(cls, db, project_id: str, page_id: str, version: int) -> PageRevision:
        row = db.execute(
            "SELECT * FROM knowledge_pages WHERE project=? AND page_id=? AND version=?",
            (project_id, page_id, version),
        ).fetchone()
        if row is None:
            raise KnowledgeError("RESOURCE_NOT_FOUND", "knowledge page version is missing")
        return cls._revision(row)

    def get(self, project_id: str, page_id: str, version: int) -> PageRevision:
        _check_count(version, "knowledge page version")
        with self._session() as db:
            return self._get(db, project_id, page_id, version)

    def current(self, project_id: str, page_id: str) -> PageRevision | None:
        with self._session() as db:
            row = db.execute(
                "SELECT * FROM knowledge_pages "
                "WHERE project=? AND page_id=? AND status='confirmed'",
                (project_id, page_id),
            ).fetchone()
            return self._revision(row) if row else None

    def draft(
        self,
        project_id: str,
        page_id: str,
        document: ParsedDocument,
        conclusion: str,
        evidence: Sequence[EvidenceRef],
    ) -> PageRevision:
        """Stage caller-curated text without promoting material from the recall layer."""
        _check_text(conclusion, "curated conclusion")
        if document.evidence.media_type != "application/pdf" or document.evidence.version is None:
            raise KnowledgeError("INVALID_PARAMETER", "expected a versioned PDF parse")
        located = {block.locate(document.evidence) for block in document.blocks}
        refs = tuple(evidence)
        if not refs or any(not isinstance(ref, EvidenceRef) or ref not in located for ref in refs):
            raise KnowledgeError("INVALID_PARAMETER", "citation is outside the parse snapshot")
        page = KnowledgePage(
            page_id, 1, "draft", tuple(dict.fromkeys(refs)), conclusion, project_id=project_id
        )
        revision = PageRevision(page, _fingerprint(document.to_dict()))
        with self._session(write=True) as db:
            prior = db.execute(
                "SELECT * FROM knowledge_pages WHERE project=? AND page_id=? AND content=? "
                "ORDER BY version DESC LIMIT 1",
                (project_id, page_id, _json(revision._content())),
            ).fetchone()
            return self._revision(prior) if prior else self._append(db, revision)

    def _append(self, db, candidate: PageRevision) -> PageRevision:
        page = candidate.page
        row = db.execute(
            "SELECT * FROM knowledge_pages WHERE project=? AND page_id=? "
            "ORDER BY version DESC LIMIT 1",
            (page.project_id, page.page_id),
        ).fetchone()
        if row is not None:
            last = self._revision(row)
            if last.page.status != "archived" and last._content() == candidate._content():
                return last
            page = replace(page, version=last.page.version + 1)
            candidate = replace(candidate, page=page)
        db.execute(
            "INSERT INTO knowledge_pages VALUES (?, ?, ?, 'draft', NULL, ?, ?)",
            (
                page.project_id,
                page.page_id,
                page.version,
                page.conclusion.casefold(),
                _json(candidate._content()),
            ),
        )
        return candidate

    def confirm(self, draft: PageRevision, confirmation_ref: str) -> PageRevision:
        """Activate the exact revision after confirmation by the trusted caller."""
        _check_text(confirmation_ref, "confirmation reference")
        if (
            Path(confirmation_ref).is_absolute()
            or PureWindowsPath(confirmation_ref).drive
            or "\\" in confirmation_ref
            or any(ord(char) < 32 for char in confirmation_ref)
        ):
            raise KnowledgeError("INVALID_PARAMETER", "expected a portable confirmation reference")
        return self._transition(draft, "confirmed", confirmation_ref)

    def archive(self, confirmed: PageRevision) -> PageRevision:
        """Archive one confirmed revision, preserving its content and confirmation."""
        return self._transition(confirmed, "archived", confirmed.confirmation_ref)

    def _transition(
        self,
        expected: PageRevision,
        status: str,
        confirmation_ref: str | None,
    ) -> PageRevision:
        page = expected.page
        key = (page.project_id, page.page_id, page.version)
        with self._session(write=True) as db:
            stored = self._get(db, *key)
            if stored.content_sha256 != expected.content_sha256:
                raise KnowledgeError("DIGEST_MISMATCH", "knowledge page content changed")
            if stored.page.status == status:
                if stored.confirmation_ref != confirmation_ref:
                    raise KnowledgeError("ACTION_CONFLICT", "confirmation reference differs")
                return stored
            if status == "confirmed":
                if (
                    stored.page.status != "draft"
                    or db.execute(
                        "SELECT 1 FROM knowledge_pages WHERE project=? AND page_id=? "
                        "AND version>? AND status <> 'draft' LIMIT 1",
                        key,
                    ).fetchone()
                ):
                    raise KnowledgeError("STATE_VERSION_MISMATCH", "page revision is superseded")
                db.execute(
                    "UPDATE knowledge_pages SET status='archived' "
                    "WHERE project=? AND page_id=? AND status='confirmed'",
                    key[:2],
                )
            elif stored.page.status != "confirmed" or stored.confirmation_ref != confirmation_ref:
                raise KnowledgeError("STATE_VERSION_MISMATCH", "page is not the confirmed revision")
            db.execute(
                "UPDATE knowledge_pages SET status=?, confirmation_ref=? "
                "WHERE project=? AND page_id=? AND version=?",
                (status, confirmation_ref, *key),
            )
            return self._get(db, *key)

    def restore(self, project_id: str, page_id: str, version: int) -> PageRevision:
        """Stage historical content for a new confirmation."""
        with self._session(write=True) as db:
            old = self._get(db, project_id, page_id, version)
            return self._append(
                db,
                PageRevision(replace(old.page, status="draft", version=1), old.source_fingerprint),
            )

    def diff(self, project_id: str, page_id: str, before: int, after: int) -> str:
        """Compare frozen conclusion text, evidence and parse fingerprints."""

        def lines(revision: PageRevision) -> list[str]:
            return json.dumps(
                revision._content(), ensure_ascii=False, sort_keys=True, indent=2
            ).splitlines()

        return "\n".join(
            unified_diff(
                lines(self.get(project_id, page_id, before)),
                lines(self.get(project_id, page_id, after)),
                str(before),
                str(after),
                lineterm="",
            )
        )

    def search(self, need: RetrievalNeed) -> tuple[KnowledgePage, ...]:
        """Look up matching active conclusions in the offline project wiki."""
        # The SQLite fixture has no source/time index. Those filters go to recall.
        if any(value is not None for value in (need.source, need.since, need.as_of)):
            return ()
        with self._session() as db:
            rows = db.execute(
                "SELECT * FROM knowledge_pages WHERE project=? AND status='confirmed' "
                "AND instr(searchable, ?) > 0 ORDER BY page_id LIMIT ?",
                (need.project_id, need.query.casefold(), need.limit),
            )
            return tuple(self._revision(row).page for row in rows)


class IngestCurator:
    """Resolve a confirmed page for the ingestion pipeline's shared parse snapshot."""

    def __init__(self, store: KnowledgePageStore, page_id: Callable[[StageOperation], str]) -> None:
        self._store = store
        self._page_id = page_id

    def confirm(self, operation: StageOperation, parsed: ParsedDocument) -> KnowledgePage | None:
        revision = self._store.current(operation.key.project_id, self._page_id(operation))
        if revision is not None and revision.source_fingerprint == _fingerprint(parsed.to_dict()):
            return revision.page
        return None
