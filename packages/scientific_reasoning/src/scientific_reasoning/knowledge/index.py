"""Rebuildable incremental index for mixed legacy and generated knowledge."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

from pydantic import AwareDatetime, Field

from ..models import SourceType, StrictContract
from .chunking import KnowledgeChunker
from .models import IngestState, KnowledgeChunk
from .parsers import (
    DocumentParseError,
    DocumentParserRegistry,
    ParsedDocument,
    ParsedSection,
)
from .retrieval import KnowledgeRetriever, RetrievalTrace


class IndexRefreshResult(StrictContract):
    scanned: int = Field(ge=0)
    updated: int = Field(ge=0)
    unchanged: int = Field(ge=0)
    removed: int = Field(ge=0)


class IndexedKnowledgeHit(StrictContract):
    page_id: str
    title: str
    relative_path: str
    content_hash: str
    source_type: SourceType
    modified_at: AwareDatetime
    chunk: KnowledgeChunk
    score: float


class IndexedSearchResult(StrictContract):
    hits: tuple[IndexedKnowledgeHit, ...]
    trace: RetrievalTrace


class KnowledgeIndex:
    def __init__(self, roots: tuple[Path, ...], index_path: Path) -> None:
        self.roots = tuple(root.resolve() for root in roots)
        self.index_path = index_path.resolve()
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def refresh(self, *, force: bool = False) -> IndexRefreshResult:
        candidates = self._candidates()
        connection = self._connect()
        updated = 0
        unchanged = 0
        try:
            with connection:
                existing = {
                    row[0]: (int(row[1]), int(row[2]))
                    for row in connection.execute(
                        "SELECT page_id, mtime_ns, size FROM knowledge_document"
                    )
                }
                live_ids = {item[0] for item in candidates}
                removed_ids = set(existing) - live_ids
                for page_id in removed_ids:
                    connection.execute(
                        "DELETE FROM knowledge_chunk WHERE page_id = ?", (page_id,)
                    )
                    connection.execute(
                        "DELETE FROM knowledge_document WHERE page_id = ?", (page_id,)
                    )
                for page_id, root_index, path, relative in candidates:
                    stat = path.stat()
                    signature = (stat.st_mtime_ns, stat.st_size)
                    if not force and existing.get(page_id) == signature:
                        unchanged += 1
                        continue
                    document, title, content_hash = self._parse(path)
                    source_type = _source_type(relative)
                    chunks = KnowledgeChunker().chunk(page_id, document)
                    connection.execute(
                        """
                        INSERT INTO knowledge_document(
                            page_id, root_index, relative_path, content_hash, title,
                            source_type, mtime_ns, size, modified_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(page_id) DO UPDATE SET
                            root_index=excluded.root_index,
                            relative_path=excluded.relative_path,
                            content_hash=excluded.content_hash,
                            title=excluded.title,
                            source_type=excluded.source_type,
                            mtime_ns=excluded.mtime_ns,
                            size=excluded.size,
                            modified_at=excluded.modified_at
                        """,
                        (
                            page_id,
                            root_index,
                            relative,
                            content_hash,
                            title,
                            source_type.value,
                            stat.st_mtime_ns,
                            stat.st_size,
                            datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat(),
                        ),
                    )
                    connection.execute(
                        "DELETE FROM knowledge_chunk WHERE page_id = ?", (page_id,)
                    )
                    connection.executemany(
                        """
                        INSERT INTO knowledge_chunk(page_id, chunk_id, body)
                        VALUES (?, ?, ?)
                        """,
                        [
                            (page_id, chunk.chunk_id, chunk.model_dump_json())
                            for chunk in chunks
                        ],
                    )
                    updated += 1
        finally:
            connection.close()
        return IndexRefreshResult(
            scanned=len(candidates),
            updated=updated,
            unchanged=unchanged,
            removed=len(removed_ids),
        )

    def search(
        self,
        query: str,
        *,
        topic_paths: tuple[str, ...],
        allowed_source_types: tuple[SourceType, ...],
        top_k: int,
        max_chunks: int,
        max_characters: int,
    ) -> IndexedSearchResult:
        connection = self._connect()
        try:
            rows = connection.execute(
                """
                SELECT page_id, root_index, relative_path, content_hash, title,
                       source_type, modified_at
                FROM knowledge_document
                ORDER BY CASE WHEN relative_path LIKE '%/current.md' THEN 0
                              WHEN relative_path LIKE 'revisions/%' THEN 2 ELSE 1 END,
                         root_index, relative_path
                """
            ).fetchall()
            selected: dict[str, tuple[object, ...]] = {}
            allowed = {item.value for item in allowed_source_types}
            for row in rows:
                relative = str(row[2])
                if str(row[5]) not in allowed:
                    continue
                if topic_paths and "." not in topic_paths and not any(
                    topic.casefold().strip("/") in relative.casefold()
                    for topic in topic_paths
                ):
                    continue
                selected.setdefault(str(row[3]), row)
            page_by_id = {str(row[0]): row for row in selected.values()}
            chunks: list[KnowledgeChunk] = []
            for page_id in page_by_id:
                chunk_rows = connection.execute(
                    "SELECT body FROM knowledge_chunk WHERE page_id = ? ORDER BY rowid",
                    (page_id,),
                ).fetchall()
                chunks.extend(
                    KnowledgeChunk.model_validate_json(item[0]) for item in chunk_rows
                )
        finally:
            connection.close()
        result = KnowledgeRetriever(tuple(chunks)).search(
            query,
            topic_paths=(),
            top_k=top_k,
            max_chunks=max_chunks,
            max_characters=max_characters,
            follow_links=True,
        )
        hits = tuple(
            IndexedKnowledgeHit(
                page_id=hit.chunk.source_id,
                title=str(page_by_id[hit.chunk.source_id][4]),
                relative_path=str(page_by_id[hit.chunk.source_id][2]),
                content_hash=str(page_by_id[hit.chunk.source_id][3]),
                source_type=SourceType(str(page_by_id[hit.chunk.source_id][5])),
                modified_at=datetime.fromisoformat(
                    str(page_by_id[hit.chunk.source_id][6])
                ),
                chunk=hit.chunk,
                score=hit.score,
            )
            for hit in result.hits
        )
        return IndexedSearchResult(hits=hits, trace=result.trace)

    def _candidates(self) -> list[tuple[str, int, Path, str]]:
        candidates: list[tuple[str, int, Path, str]] = []
        for root_index, root in enumerate(self.roots):
            if not root.is_dir():
                continue
            for path in sorted(root.rglob("*")):
                if not path.is_file():
                    continue
                suffix = path.suffix.casefold()
                relative = path.relative_to(root).as_posix()
                if suffix not in {".md", ".markdown"} and not (
                    suffix == ".json" and "pages" in path.relative_to(root).parts
                ):
                    continue
                page_id = f"local:{root_index}:{relative}"
                candidates.append((page_id, root_index, path, relative))
        return candidates

    def _parse(self, path: Path) -> tuple[ParsedDocument, str, str]:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if path.suffix.casefold() == ".json":
            payload = json.loads(raw.decode("utf-8"))
            title = (
                str(payload.get("title", path.stem))
                if isinstance(payload, dict)
                else path.stem
            )
            text = _json_text(payload)
            section = ParsedSection(
                section_path=(title,),
                text=text,
                character_start=0,
                character_end=len(text),
            )
            return (
                ParsedDocument(
                    path=path, state=IngestState.PARSED, sections=(section,)
                ),
                title,
                digest,
            )
        try:
            document = DocumentParserRegistry().parse(path)
        except DocumentParseError:
            raise
        text = raw.decode("utf-8-sig", errors="replace")
        title = next(
            (
                line[2:].strip()
                for line in text.splitlines()
                if line.startswith("# ")
            ),
            path.stem,
        )
        return document, title, digest

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.index_path)
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        try:
            self._initialize_database()
        except sqlite3.DatabaseError:
            quarantine = self.index_path.with_name(
                f"{self.index_path.name}.corrupt-{time.time_ns()}"
            )
            self.index_path.replace(quarantine)
            self._initialize_database()

    def _initialize_database(self) -> None:
        connection = self._connect()
        try:
            with connection:
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS knowledge_document (
                        page_id TEXT PRIMARY KEY,
                        root_index INTEGER NOT NULL,
                        relative_path TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        title TEXT NOT NULL,
                        source_type TEXT NOT NULL,
                        mtime_ns INTEGER NOT NULL,
                        size INTEGER NOT NULL,
                        modified_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS knowledge_chunk (
                        page_id TEXT NOT NULL REFERENCES knowledge_document(page_id)
                            ON DELETE CASCADE,
                        chunk_id TEXT NOT NULL,
                        body TEXT NOT NULL,
                        PRIMARY KEY(page_id, chunk_id)
                    );
                    """
                )
        finally:
            connection.close()


def _json_text(value: object) -> str:
    if isinstance(value, dict):
        return "\n".join(
            f"{key}: {_json_text(item)}" for key, item in value.items()
        )
    if isinstance(value, list):
        return "\n".join(_json_text(item) for item in value)
    return str(value)


def _source_type(relative: str) -> SourceType:
    lowered = relative.casefold()
    if "method" in lowered:
        return SourceType.KNOWLEDGE_METHOD
    if "literature" in lowered:
        return SourceType.KNOWLEDGE_LITERATURE
    return SourceType.KNOWLEDGE_CONCEPT
