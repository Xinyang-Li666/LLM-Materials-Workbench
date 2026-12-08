"""Local adapters for the existing ingest, knowledge page and recall contracts."""

import re
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from time import monotonic, sleep
from typing import TYPE_CHECKING
from uuid import NAMESPACE_URL, uuid5

from .chunking import Chunk, ParsedBlock, ParsedDocument
from .curator import SQLiteKnowledgePages
from .evidence import EvidenceRef, KnowledgeError
from .ingest import StageOperation, Vector
from .manifest import IndexReceipt
from .memory import SQLiteMemory
from .retrieval import ActiveLiterature, RecallHit, RetrievalNeed

if TYPE_CHECKING:
    from mineru.doclib.client import DoclibClient
    from qdrant_client import QdrantClient, models


class MinerUFlashParser:
    """Read located Markdown from a host-bound local MinerU Doclib client."""

    parser_config = "flash-local"

    def __init__(self, client: "DoclibClient", root: Path, *, wait_seconds: float = 75) -> None:
        self._client = client
        self._root = root
        self._wait_seconds = wait_seconds

    def parse(
        self, operation: StageOperation, source: EvidenceRef, content: bytes
    ) -> ParsedDocument:
        from mineru.doclib.types import ParseRequest
        from mineru.parser.page_range import parse_page_range_set

        if operation.config.parser_config != self.parser_config:
            raise KnowledgeError("INVALID_PARAMETER", "unexpected MinerU parse configuration")
        if not content.startswith(b"%PDF-") or operation.key.sha256 != source.sha256:
            raise KnowledgeError("INVALID_PARAMETER", "expected the operation's source PDF")
        response = self._client.ensure_parse(
            ParseRequest(path=str(source.resolve(self._root)), tier="flash", remote=False)
        )
        if response.sha256 != source.sha256 or response.tier != "flash":
            raise KnowledgeError("DIGEST_MISMATCH", "MinerU returned a different source or tier")
        if response.status != "done":
            if not response.wait_parse_ids:
                raise KnowledgeError("NATIVE_FAILED", "MinerU omitted pending parse IDs")
            self._wait(response.wait_parse_ids)

        pages, blocks = [], []
        for page in sorted(parse_page_range_set(response.page_range)):
            result = self._client.get_doc_content(
                source.sha256, tier="flash", page_range=str(page), no_marker=True
            )
            if result.sha256 != source.sha256 or result.tier != "flash":
                raise KnowledgeError("DIGEST_MISMATCH", "MinerU page source changed")
            if result.truncated:
                raise KnowledgeError("EVIDENCE_UNAVAILABLE", "MinerU page exceeded read limit")
            pages.append(result.content)
            blocks.extend(_markdown_blocks(result.content, page))
        return ParsedDocument(source, "\n\n".join(pages), tuple(blocks))

    def _wait(self, parse_ids: list[int]) -> None:
        deadline = monotonic() + self._wait_seconds
        pending = set(parse_ids)
        while pending:
            if monotonic() >= deadline:
                raise KnowledgeError("RECONCILIATION_REQUIRED", "MinerU Flash parse is pending")
            for parse_id in tuple(pending):
                status = self._client.get_parse(parse_id).status
                if status == "done":
                    pending.remove(parse_id)
                elif status not in {"pending", "parsing"}:
                    raise KnowledgeError("NATIVE_FAILED", "MinerU Flash parse failed")
            if pending:
                sleep(min(0.25, max(0, deadline - monotonic())))


def _markdown_blocks(markdown: str, page: int) -> Iterator[ParsedBlock]:
    paragraph = table = 0
    for text in re.split(r"\n[ \t]*\n", markdown.strip()):
        if not text.strip():
            continue
        if re.match(r"#{1,6}\s", text):
            yield ParsedBlock("section", text, page)
        elif text.lstrip().startswith(("<table", "|")):
            table += 1
            yield ParsedBlock("table", text, page, table=table)
        else:
            paragraph += 1
            yield ParsedBlock("paragraph", text, page, paragraph=paragraph)


class BgeM3Embedder:
    """Normalized CPU embeddings from a pinned local BAAI/bge-m3 snapshot."""

    dimension = 1024

    def __init__(self, snapshot: Path) -> None:
        from sentence_transformers import SentenceTransformer

        if not snapshot.is_dir():
            raise KnowledgeError("EVIDENCE_UNAVAILABLE", "BGE-M3 snapshot is unavailable")
        self.index_config = f"BAAI/bge-m3@{snapshot.name}:dense-cosine-normalized"
        self._model = SentenceTransformer(
            str(snapshot.resolve()), device="cpu", local_files_only=True
        )

    def encode(self, texts: Sequence[str]) -> tuple[Vector, ...]:
        if not texts:
            return ()
        try:
            vectors = self._model.encode(
                list(texts), normalize_embeddings=True, show_progress_bar=False
            )
        except (OSError, RuntimeError):
            raise KnowledgeError("EVIDENCE_UNAVAILABLE", "BGE-M3 encoding failed") from None
        return tuple(tuple(vector.tolist()) for vector in vectors)

    def embed(self, operation: StageOperation, chunks: tuple[Chunk, ...]) -> tuple[Vector, ...]:
        if operation.config.index_config != self.index_config:
            raise KnowledgeError("INVALID_PARAMETER", "BGE-M3 index configuration changed")
        return self.encode([chunk.text for chunk in chunks])


class QdrantRecallLayer:
    """Index and search explicitly bound literature revisions for one project."""

    def __init__(
        self,
        client: "QdrantClient",
        embedder: BgeM3Embedder,
        active_literature: ActiveLiterature,
        project_id: str,
        operations: Iterable[StageOperation],
        score_threshold: float,
    ) -> None:
        self._client = client
        self._embedder = embedder
        self._active = active_literature
        self._project = project_id
        self._operations = tuple(operations)
        if not -1 <= score_threshold <= 1:
            raise KnowledgeError("INVALID_PARAMETER", "invalid cosine score threshold")
        self._score_threshold = score_threshold
        for operation in self._operations:
            if (
                operation.key.project_id != project_id
                or operation.stage != "indexed"
                or operation.config.index_config != embedder.index_config
            ):
                raise KnowledgeError("INVALID_PARAMETER", "invalid Qdrant collection binding")

    def index(
        self, operation: StageOperation, chunks: tuple[Chunk, ...], vectors: tuple[Vector, ...]
    ) -> IndexReceipt:
        from qdrant_client import models

        if operation not in self._operations:
            raise KnowledgeError("ACCESS_DENIED", "Qdrant operation is outside the index binding")
        key, collection = operation.key, operation.collection
        if (
            len(chunks) != len(vectors)
            or any(len(vector) != self._embedder.dimension for vector in vectors)
            or any(chunk.evidence.sha256 != key.sha256 for chunk in chunks)
        ):
            raise KnowledgeError(
                "INVALID_PARAMETER", "chunks or vectors do not match the operation"
            )

        points = [
            models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, operation.operation_id + "/" + chunk.chunk_id)),
                vector=list(vector),
                payload={
                    "project_id": key.project_id,
                    "source": operation.metadata.source_id,
                    "sha256": key.sha256,
                    # Reused parse snapshots carry their original EvidenceRef version.
                    "revision": key.revision,
                    "evidence": chunk.evidence.to_dict(),
                    "char_range": [chunk.start, chunk.end],
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        from qdrant_client.http.exceptions import UnexpectedResponse

        with _qdrant_errors():
            if not self._client.collection_exists(collection):
                try:
                    self._client.create_collection(
                        collection,
                        vectors_config=models.VectorParams(
                            size=self._embedder.dimension, distance=models.Distance.COSINE
                        ),
                    )
                except UnexpectedResponse as exc:
                    if exc.status_code != 409:
                        raise
            if not points:
                return IndexReceipt(collection, 0)
            receipt = self._client.upsert(collection, points, wait=True)
        if receipt.status != models.UpdateStatus.COMPLETED:
            raise KnowledgeError("RECONCILIATION_REQUIRED", "Qdrant write is not committed")
        return IndexReceipt(collection, len(points))

    def search(self, need: RetrievalNeed) -> tuple[RecallHit, ...]:
        if need.project_id != self._project or need.since is not None or need.as_of is not None:
            return ()
        active = {}
        collections = {}
        for operation in self._operations:
            source = operation.metadata.source_id
            if need.source is not None and source != need.source:
                continue
            key = operation.key
            if key.sha256 not in active:
                active[key.sha256] = self._active.active_revision(self._project, key.sha256)
            if active[key.sha256] == key.revision:
                collections.setdefault((operation.collection, source), set()).add(
                    (key.sha256, key.revision)
                )
        if not collections:
            return ()

        (query,) = self._embedder.encode([need.query])
        ranked = []
        for (collection, source), revisions in collections.items():
            ranked.extend(self._query(collection, source, revisions, query, need.limit))
        ranked.sort(key=lambda point: (-point.score, str(point.id)))
        return tuple(self._recall_hit(point) for point in ranked[: need.limit])

    def _query(
        self,
        collection: str,
        source: str,
        revisions: set[tuple[str, int]],
        query: Vector,
        limit: int,
    ) -> list["models.ScoredPoint"]:
        from qdrant_client import models
        from qdrant_client.http.exceptions import UnexpectedResponse

        def equals(key: str, value: str | int) -> models.FieldCondition:
            return models.FieldCondition(key=key, match=models.MatchValue(value=value))

        query_filter = models.Filter(
            must=[equals("project_id", self._project), equals("source", source)],
            should=[
                models.Filter(must=[equals("sha256", digest), equals("revision", revision)])
                for digest, revision in sorted(revisions)
            ],
        )
        with _qdrant_errors():
            try:
                return self._client.query_points(
                    collection,
                    query=list(query),
                    query_filter=query_filter,
                    score_threshold=self._score_threshold,
                    limit=limit,
                    with_payload=True,
                ).points
            except UnexpectedResponse as exc:
                if exc.status_code == 404:
                    raise KnowledgeError(
                        "EVIDENCE_UNAVAILABLE", "active index is missing"
                    ) from None
                raise

    @staticmethod
    def _recall_hit(point: "models.ScoredPoint") -> RecallHit:
        try:
            payload = point.payload or {}
            evidence = EvidenceRef.from_dict(payload["evidence"])
            start, end = payload["char_range"]
            if evidence.sha256 != payload["sha256"]:
                raise ValueError
            if type(start) is not int or type(end) is not int or not 0 <= start < end:
                raise ValueError
            return RecallHit(
                "literature",
                evidence,
                project_id=payload["project_id"],
                hit_source=payload["source"],
                revision=payload["revision"],
                char_range=(start, end),
            )
        except (KeyError, TypeError, ValueError):
            raise KnowledgeError("NATIVE_FAILED", "invalid Qdrant evidence payload") from None


@contextmanager
def _qdrant_errors() -> Iterator[None]:
    from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

    try:
        yield
    except ResponseHandlingException:
        raise KnowledgeError("EVIDENCE_UNAVAILABLE", "Qdrant request could not complete") from None
    except UnexpectedResponse as exc:
        code = "EVIDENCE_UNAVAILABLE" if exc.status_code >= 500 else "NATIVE_FAILED"
        raise KnowledgeError(code, "Qdrant rejected the operation") from None


class LiveConfirmationLayer(SQLiteKnowledgePages):
    """Use the versioned SQLite confirmation store directly."""


class LiveMemoryStore(SQLiteMemory):
    """SQLite MemoryStore fallback until native TiMem semantics are accepted."""
