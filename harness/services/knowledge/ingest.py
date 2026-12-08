"""Offline PDF ingest orchestration. Real adapters are deferred to P1 and later."""

import os
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
from typing import Literal, ParamSpec, Protocol, TypeVar

from .chunking import Chunk, ParsedBlock, ParsedDocument, chunk_document
from .evidence import (
    EvidenceRef,
    KnowledgeError,
    _check_count,
    _check_text,
    _fingerprint,
    _json,
    _resolve_under_root,
)
from .manifest import (
    _STATES,
    IndexReceipt,
    IngestConfig,
    IngestKey,
    IngestManifest,
    IngestState,
    ManifestRecord,
    SourceMetadata,
)
from .retrieval import KnowledgePage

IngestMode = Literal["index-only", "full"]
Vector = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class StageOperation:
    """Stable stage identity for adapter replay across interrupted checkpoints."""

    key: IngestKey
    stage: IngestState
    config: IngestConfig
    metadata: SourceMetadata

    @property
    def operation_id(self) -> str:
        """Return the stable operation ID for reconciliation and replay."""
        return _fingerprint([*self.key._params(), self.stage])

    @property
    def collection(self) -> str:
        """Scope collections by project, source and parse/index configurations."""
        return "literature-" + _fingerprint(
            [
                self.key.project_id,
                self.metadata.source_id,
                self.config.parse_fingerprint,
                self.config.index_fingerprint,
            ]
        )


class Parser(Protocol):
    """Parse an immutable PDF to the shared Markdown and locator snapshot."""

    def parse(
        self, operation: StageOperation, source: EvidenceRef, content: bytes
    ) -> ParsedDocument:
        """Return parsed content bound to the supplied versioned source."""
        ...


class Embedder(Protocol):
    """Embed located chunks using the frozen index configuration."""

    def embed(self, operation: StageOperation, chunks: tuple[Chunk, ...]) -> tuple[Vector, ...]:
        """Return one vector in input order for each chunk."""
        ...


class Indexer(Protocol):
    """Index vectors and locators in the operation's collection."""

    def index(
        self,
        operation: StageOperation,
        chunks: tuple[Chunk, ...],
        vectors: tuple[Vector, ...],
    ) -> IndexReceipt:
        """Reconcile by operation ID before retry and tag each hit with the key's revision."""
        ...


class Curator(Protocol):
    """Resolve a knowledge page against the shared parse and confirmation evidence."""

    def confirm(self, operation: StageOperation, parsed: ParsedDocument) -> KnowledgePage | None:
        """Return a confirmed page or None while confirmation is pending."""
        ...


class Publisher(Protocol):
    """Bridge to the formal store, which checks its own approval and retains the receipt."""

    def publish(
        self,
        operation: StageOperation,
        parsed: ParsedDocument,
        page: KnowledgePage,
    ) -> EvidenceRef | None:
        """Reconcile by operation ID and return a receipt, or None while approval is pending."""
        ...


class FixtureParser:
    """Emit a synthetic Markdown and locator fixture from synthetic PDF bytes."""

    def parse(
        self, operation: StageOperation, source: EvidenceRef, content: bytes
    ) -> ParsedDocument:
        """Return deterministic sections, paragraphs and tables for the PDF fixture."""
        if not content.startswith(b"%PDF-"):
            raise KnowledgeError("INVALID_PARAMETER", "expected a synthetic PDF fixture")
        blocks = (
            ParsedBlock("section", "Synthetic", page=1),
            ParsedBlock("paragraph", "Synthetic source sentence.", page=1, paragraph=1),
            ParsedBlock("table", "| field | fixture-value |", page=2, table=1),
        )
        return ParsedDocument(source, "# " + "\n\n".join(b.text for b in blocks), blocks)


class FixtureEmbedder:
    """Generate deterministic vectors without downloading or running a model."""

    def embed(self, operation: StageOperation, chunks: tuple[Chunk, ...]) -> tuple[Vector, ...]:
        """Use a chunk digest byte and character count as synthetic vector values."""
        return tuple(
            (int(chunk.chunk_id[:2], 16) / 255, float(len(chunk.text))) for chunk in chunks
        )


class FixtureIndexer:
    """Return a synthetic index receipt without connecting to a service."""

    def index(
        self,
        operation: StageOperation,
        chunks: tuple[Chunk, ...],
        vectors: tuple[Vector, ...],
    ) -> IndexReceipt:
        """Acknowledge all fixture vectors in the requested collection."""
        return IndexReceipt(operation.collection, len(vectors))


class FixtureCurator:
    """Use an explicitly confirmed synthetic conclusion."""

    def __init__(self, conclusion: str, *, confirmed: bool = False) -> None:
        self._conclusion = conclusion
        self._confirmed = confirmed

    def confirm(self, operation: StageOperation, parsed: ParsedDocument) -> KnowledgePage | None:
        """Return a synthetic page only when confirmation is supplied."""
        if not self._confirmed:
            return None
        return KnowledgePage(
            f"fixture-{operation.key.sha256}",
            operation.key.revision,
            "confirmed",
            (parsed.blocks[0].locate(parsed.evidence),),
            self._conclusion,
            project_id=operation.key.project_id,
        )


class FixturePublisher:
    """Return a synthetic formal-store reference with zero external writes."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def publish(
        self,
        operation: StageOperation,
        parsed: ParsedDocument,
        page: KnowledgePage,
    ) -> EvidenceRef:
        """Persist a verifiable synthetic receipt using the stable stage ID."""
        content = _json(
            {
                "fixture_kind": "synthetic_offline",
                "operation_id": operation.operation_id,
                "page_id": page.page_id,
                "page_version": page.version,
                "source": parsed.evidence.to_dict(),
            }
        ).encode("utf-8")
        receipt = EvidenceRef(
            f"fixture/formal/{operation.operation_id}.json",
            sha256(content).hexdigest(),
            len(content),
            "application/json",
            version=operation.key.revision,
        )
        _store_artifact(self._root, receipt, content)
        return receipt


class IngestPipeline:
    """Resume either ingest route using the last successful manifest checkpoint."""

    def __init__(
        self,
        manifest: IngestManifest,
        *,
        parser: Parser,
        embedder: Embedder,
        indexer: Indexer,
        curator: Curator | None = None,
        publisher: Publisher | None = None,
        lease_seconds: int = 1800,
    ) -> None:
        _check_count(lease_seconds, "stage lease duration")
        self.manifest = manifest
        self._parser = parser
        self._embedder = embedder
        self._indexer = indexer
        self._curator = curator
        self._publisher = publisher
        self._lease_seconds = lease_seconds

    def receive(
        self,
        project_id: str,
        content: bytes,
        metadata: SourceMetadata,
        config: IngestConfig,
    ) -> ManifestRecord:
        """Commit a content-addressed source, or return its original project receipt."""
        _check_text(project_id, "project ID")
        if not isinstance(content, bytes) or not content.startswith(b"%PDF-"):
            raise KnowledgeError("INVALID_PARAMETER", "expected PDF bytes")
        digest = sha256(content).hexdigest()
        source = EvidenceRef(
            f"knowledge/原文/{digest}/source.pdf", digest, len(content), "application/pdf"
        )
        with self.manifest._write() as db:
            previous = self.manifest._received(db, project_id, digest)
            if previous:
                source.resolve(self.manifest.root)
                return previous[0]
            _store_artifact(self.manifest.root, source, content)
            initial = ManifestRecord(
                IngestKey(project_id, digest, 1),
                "received",
                source,
                metadata,
                config,
                datetime.now(UTC),
                "Immutable source received",
            )
            self.manifest._append(db, initial)
            return initial

    def reprocess(self, key: IngestKey, config: IngestConfig) -> ManifestRecord:
        """Start or replay a configuration revision without replacing older snapshots."""
        with self.manifest._write() as db:
            original = self.manifest._latest(db, key)
            original.source.resolve(self.manifest.root)
            received = self.manifest._received(db, key.project_id, key.sha256)
            for record in received:
                if (record.parse_fingerprint, record.index_fingerprint) == (
                    config.parse_fingerprint,
                    config.index_fingerprint,
                ):
                    return record
            record = ManifestRecord(
                replace(key, revision=received[-1].key.revision + 1),
                "received",
                original.source,
                original.metadata,
                config,
                datetime.now(UTC),
                "Processing configuration revision received",
            )
            self.manifest._append(db, record)
            return record

    def run(
        self,
        key: IngestKey,
        *,
        mode: IngestMode = "index-only",
        publish: bool = False,
    ) -> ManifestRecord:
        """Advance to the selected route's stop or return the last committed state."""
        if (
            mode not in ("index-only", "full")
            or type(publish) is not bool
            or (publish and mode != "full")
        ):
            raise KnowledgeError("INVALID_PARAMETER", "invalid ingest route")
        target = 2 if mode == "index-only" else (4 if publish else 3)
        wait_until = monotonic() + 30
        while True:
            with self.manifest._write() as db:
                record = self.manifest._latest(db, key)
                step = _STATES.index(record.state)
                if step >= target:
                    return record
                stage = _STATES[step + 1]
                operation = StageOperation(key, stage, record.config, record.metadata)
                operation_id = operation.operation_id
                # Revisions with the same parser share one immutable snapshot.
                slot = f"parsed:{record.parse_fingerprint}" if stage == "parsed" else operation_id
                token = self.manifest._claim(db, key, slot, operation_id, self._lease_seconds)
            if token is None:
                if monotonic() >= wait_until:
                    raise KnowledgeError("RECONCILIATION_REQUIRED", "ingest stage is in progress")
                sleep(0.02)
                continue
            failure = None
            parsed_payload = None
            try:
                with self.manifest._session() as db:
                    snapshot = self.manifest._snapshot(db, record)
                updated, parsed = self._advance(record, operation, snapshot)
                if parsed is not None:
                    parsed_payload = _json(parsed.to_dict())
            except _AdapterFailure as exc:
                failure = KnowledgeError(exc.code, f"{stage} adapter did not commit a receipt")
            except KnowledgeError as exc:
                failure = exc
            except OSError:
                failure = KnowledgeError("EVIDENCE_UNAVAILABLE", "ingest artifact is unavailable")
            with self.manifest._write() as db:
                self.manifest._consume_claim(db, key, slot, operation_id, token)
                if self.manifest._latest(db, key).state != record.state:
                    raise KnowledgeError("STATE_VERSION_MISMATCH", "ingest checkpoint changed")
                if failure is not None:
                    self.manifest._record_failure(db, key, stage, failure.code)
                elif updated is not None:
                    if parsed_payload is not None:
                        self.manifest._save_snapshot(db, record, parsed_payload)
                    self.manifest._append(db, replace(updated, timestamp=datetime.now(UTC)))
            if failure is not None:
                raise failure
            if updated is None:
                return record
            wait_until = monotonic() + 30

    def _advance(
        self,
        record: ManifestRecord,
        operation: StageOperation,
        snapshot: ParsedDocument | None,
    ) -> tuple[ManifestRecord | None, ParsedDocument | None]:
        next_record = replace(record, state=operation.stage)
        if operation.stage == "parsed":
            if snapshot is not None:
                return replace(next_record, summary="Committed parse reused"), None
            source = replace(record.source, version=record.key.revision)
            content = source.resolve(self.manifest.root).read_bytes()
            parsed = _call(self._parser.parse, operation, source, content)
            if not isinstance(parsed, ParsedDocument) or parsed.evidence != source:
                raise _AdapterFailure
            return replace(next_record, summary="Versioned Markdown and locators committed"), parsed
        if snapshot is None:
            raise KnowledgeError("EVIDENCE_UNAVAILABLE", "committed parse snapshot is missing")
        if operation.stage == "indexed":
            chunks = chunk_document(snapshot, record.config.chunking)
            vectors = _call(self._embedder.embed, operation, chunks)
            if not isinstance(vectors, tuple) or len(chunks) != len(vectors):
                raise _AdapterFailure
            result = _call(self._indexer.index, operation, chunks, vectors)
            if (
                not isinstance(result, IndexReceipt)
                or result.collection != operation.collection
                or result.indexed_chunks > len(chunks)
                or (result.indexed_chunks < len(chunks) and not result.truncated)
            ):
                raise _AdapterFailure
            summary = "Index committed with truncation" if result.truncated else "Index committed"
            return replace(next_record, summary=summary, index_receipt=result), None
        if operation.stage == "curated":
            page = (
                None if self._curator is None else _call(self._curator.confirm, operation, snapshot)
            )
            if page is None:
                return None, None
            known = {block.locate(snapshot.evidence) for block in snapshot.blocks}
            if (
                not isinstance(page, KnowledgePage)
                or page.status != "confirmed"
                or page.project_id != operation.key.project_id
                or (not known.issuperset(page.evidence))
            ):
                raise _AdapterFailure
            return replace(
                next_record, summary="Confirmed wiki page committed", knowledge_page=page
            ), None
        if record.knowledge_page is None:
            raise KnowledgeError("MANIFEST_MISMATCH", "formal step is missing its confirmed page")
        publication = (
            None
            if self._publisher is None
            else _call(
                self._publisher.publish,
                operation,
                snapshot,
                record.knowledge_page,
            )
        )
        if publication is None:
            return None, None
        if not isinstance(publication, EvidenceRef):
            raise _AdapterFailure
        return replace(
            next_record, summary="Formal receipt linked", publication_ref=publication
        ), None


def _store_artifact(root: Path, artifact: EvidenceRef, content: bytes) -> None:
    path = _resolve_under_root(root, artifact.relative_path)
    if path.exists():
        artifact.resolve(root)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class _AdapterFailure(Exception):
    """Internal marker for an unsuccessful adapter call or malformed output."""

    def __init__(self, code: str = "NATIVE_FAILED") -> None:
        self.code = code


_P = ParamSpec("_P")
_T = TypeVar("_T")


def _call(adapter: Callable[_P, _T], *args: _P.args, **kwargs: _P.kwargs) -> _T:
    try:
        return adapter(*args, **kwargs)
    except sqlite3.OperationalError:
        raise _AdapterFailure("EVIDENCE_UNAVAILABLE") from None
    except KnowledgeError as error:
        if error.code == "RECONCILIATION_REQUIRED":
            raise _AdapterFailure(error.code) from None
        raise _AdapterFailure from None
    except Exception:
        raise _AdapterFailure from None
