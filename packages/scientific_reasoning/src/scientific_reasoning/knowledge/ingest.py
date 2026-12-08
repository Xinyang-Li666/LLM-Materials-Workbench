"""Incremental parse, retrieve, extract, validate, and commit coordination."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field

from ..models import NonEmptyStr, PermissionLevel, StrictContract
from .chunking import KnowledgeChunker
from .models import (
    ExtractionIdentity,
    IngestRecord,
    IngestState,
    KnowledgeSource,
    KnowledgeSourceKind,
)
from .parsers import DocumentParseError, DocumentParserRegistry
from .retrieval import KnowledgeRetriever, RetrievalTrace
from .source_registry import SourceAssetRecord
from .store import KnowledgeStore


class IngestRequest(StrictContract):
    request_id: NonEmptyStr
    source: KnowledgeSource
    path: Path
    query: NonEmptyStr
    topic_paths: tuple[NonEmptyStr, ...] = ()
    top_k: int = Field(gt=0)
    max_chunks: int = Field(gt=0)
    max_characters: int = Field(gt=0)
    permission_level: PermissionLevel

    @classmethod
    def from_asset(
        cls,
        asset: SourceAssetRecord,
        *,
        request_id: str,
        query: str,
        top_k: int,
        max_chunks: int,
        max_characters: int,
        permission_level: PermissionLevel,
        topic_paths: tuple[str, ...] = (),
    ) -> IngestRequest:
        return cls(
            request_id=request_id,
            source=_knowledge_source_from_asset(asset),
            path=asset.asset_path,
            query=query,
            topic_paths=topic_paths,
            top_k=top_k,
            max_chunks=max_chunks,
            max_characters=max_characters,
            permission_level=permission_level,
        )


class PrepareRequest(StrictContract):
    request_id: NonEmptyStr
    source: KnowledgeSource
    path: Path

    @classmethod
    def from_asset(
        cls,
        asset: SourceAssetRecord,
        *,
        request_id: str,
    ) -> PrepareRequest:
        return cls(
            request_id=request_id,
            source=_knowledge_source_from_asset(asset),
            path=asset.asset_path,
        )


class PrepareResult(StrictContract):
    request_id: NonEmptyStr
    source_id: NonEmptyStr
    state: IngestState
    state_history: tuple[IngestState, ...]
    ingest_id: NonEmptyStr | None = None
    duplicate: bool = False
    chunk_count: int = Field(ge=0)
    failure_code: NonEmptyStr | None = None


class IngestResult(StrictContract):
    request_id: NonEmptyStr
    source_id: NonEmptyStr
    state: IngestState
    state_history: tuple[IngestState, ...]
    ingest_id: NonEmptyStr | None = None
    duplicate: bool = False
    failure_code: NonEmptyStr | None = None
    retrieval_trace: RetrievalTrace | None = None


class KnowledgeExtractor(Protocol):
    def extract(
        self,
        *,
        kind: KnowledgeSourceKind,
        request_id: str,
        role: str,
        evidence_refs: tuple[str, ...],
        selected_excerpts: tuple[str, ...],
        permission_level: PermissionLevel,
        evidence_conflict: bool = False,
    ) -> BaseModel: ...


class KnowledgePreparationCoordinator:
    """Parse and persist local knowledge without constructing a model client."""

    def __init__(
        self,
        store: KnowledgeStore,
        *,
        parsers: DocumentParserRegistry | None = None,
        chunker: KnowledgeChunker | None = None,
    ) -> None:
        self._store = store
        self._parsers = parsers or DocumentParserRegistry()
        self._chunker = chunker or KnowledgeChunker()

    def prepare(self, request: PrepareRequest) -> PrepareResult:
        try:
            actual_hash = sha256(request.path.read_bytes()).hexdigest()
        except OSError:
            return self._failed(request, (), "DOCUMENT_UNREADABLE")
        if actual_hash != request.source.content_hash:
            return self._failed(request, (), "SOURCE_HASH_MISMATCH")

        existing = self._store.lookup(actual_hash)
        if existing is not None:
            chunks = self._store.load_chunks(existing.ingest_id)
            duplicate_history = (IngestState.PARSED, IngestState.INDEXED)
            self._progress(request, duplicate_history)
            return PrepareResult(
                request_id=request.request_id,
                source_id=request.source.source_id,
                state=IngestState.INDEXED,
                state_history=duplicate_history,
                ingest_id=existing.ingest_id,
                duplicate=True,
                chunk_count=len(chunks),
            )

        try:
            document = self._parsers.parse(request.path)
        except DocumentParseError as exc:
            return self._failed(request, (), exc.code)
        if document.state is IngestState.OCR_REQUIRED:
            return self._terminal(request, IngestState.OCR_REQUIRED)

        history: tuple[IngestState, ...] = (IngestState.PARSED,)
        self._progress(request, history)
        chunks = self._chunker.chunk(request.source.source_id, document)
        try:
            committed = self._store.prepare(request.source, chunks)
        except (OSError, ValueError):
            return self._failed(request, history, "STORAGE_COMMIT_FAILED")
        history += (IngestState.INDEXED,)
        self._progress(request, history)
        return PrepareResult(
            request_id=request.request_id,
            source_id=request.source.source_id,
            state=IngestState.INDEXED,
            state_history=history,
            ingest_id=committed.ingest_id,
            duplicate=not committed.created,
            chunk_count=len(chunks),
        )

    def _progress(
        self,
        request: PrepareRequest,
        history: tuple[IngestState, ...],
    ) -> None:
        self._store.record_progress(
            request.request_id,
            IngestRecord(
                ingest_id=request.request_id,
                source_id=request.source.source_id,
                state=history[-1],
                state_history=history,
            ),
        )

    def _failed(
        self,
        request: PrepareRequest,
        history: tuple[IngestState, ...],
        code: str,
    ) -> PrepareResult:
        failed_history = (*history, IngestState.FAILED)
        self._store.record_progress(
            request.request_id,
            IngestRecord(
                ingest_id=request.request_id,
                source_id=request.source.source_id,
                state=IngestState.FAILED,
                state_history=failed_history,
                failure_code=code,
            ),
        )
        return PrepareResult(
            request_id=request.request_id,
            source_id=request.source.source_id,
            state=IngestState.FAILED,
            state_history=failed_history,
            chunk_count=0,
            failure_code=code,
        )

    def _terminal(self, request: PrepareRequest, state: IngestState) -> PrepareResult:
        history = (state,)
        self._store.record_progress(
            request.request_id,
            IngestRecord(
                ingest_id=request.request_id,
                source_id=request.source.source_id,
                state=state,
                state_history=history,
                failure_code=state.value.upper(),
            ),
        )
        return PrepareResult(
            request_id=request.request_id,
            source_id=request.source.source_id,
            state=state,
            state_history=history,
            chunk_count=0,
            failure_code=state.value.upper(),
        )


class IngestCoordinator:
    def __init__(
        self,
        store: KnowledgeStore,
        extractor: KnowledgeExtractor,
        *,
        parsers: DocumentParserRegistry | None = None,
        chunker: KnowledgeChunker | None = None,
    ) -> None:
        self._store = store
        self._extractor = extractor
        self._parsers = parsers or DocumentParserRegistry()
        self._chunker = chunker or KnowledgeChunker()

    def ingest(self, request: IngestRequest) -> IngestResult:
        try:
            actual_hash = sha256(request.path.read_bytes()).hexdigest()
        except OSError:
            return self._failed(request, (), "DOCUMENT_UNREADABLE")
        if actual_hash != request.source.content_hash:
            return self._failed(request, (), "SOURCE_HASH_MISMATCH")

        existing = self._store.lookup(actual_hash)
        if existing is None:
            try:
                document = self._parsers.parse(request.path)
            except DocumentParseError as exc:
                return self._failed(request, (), exc.code)
            if document.state is IngestState.OCR_REQUIRED:
                return self._terminal(
                    request, (IngestState.OCR_REQUIRED,), IngestState.OCR_REQUIRED
                )
            chunks = self._chunker.chunk(request.source.source_id, document)
        else:
            chunks = self._store.load_chunks(existing.ingest_id)
        history: tuple[IngestState, ...] = (IngestState.PARSED,)
        self._progress(request, history)
        history += (IngestState.INDEXED,)
        self._progress(request, history)
        retrieval = KnowledgeRetriever(chunks).search(
            request.query,
            topic_paths=request.topic_paths,
            top_k=request.top_k,
            max_chunks=request.max_chunks,
            max_characters=request.max_characters,
        )
        if not retrieval.hits:
            return self._failed(request, history, "NO_RELEVANT_KNOWLEDGE", retrieval.trace)
        identity = ExtractionIdentity.create(
            source_revision_key=request.source.content_hash,
            selected_chunk_hashes=tuple(hit.chunk.text_hash for hit in retrieval.hits),
            query=request.query,
            topic_scope=request.topic_paths,
            kind=request.source.kind.value,
            schema_version="knowledge-extraction-v1",
            prompt_version="knowledge-ingest-v1",
            model_policy_version="router-policy-v1",
            permission_scope=request.permission_level.value,
        )
        duplicate = self._store.lookup_extraction(identity.extraction_key)
        if duplicate is not None:
            return IngestResult(
                request_id=request.request_id,
                source_id=request.source.source_id,
                state=IngestState.COMMITTED,
                state_history=_SUCCESS_HISTORY,
                ingest_id=duplicate.ingest_id,
                duplicate=True,
                retrieval_trace=retrieval.trace,
            )

        try:
            extraction = self._extractor.extract(
                kind=request.source.kind,
                request_id=request.request_id,
                role="knowledge_ingest",
                evidence_refs=tuple(hit.chunk.chunk_id for hit in retrieval.hits),
                selected_excerpts=tuple(hit.chunk.text for hit in retrieval.hits),
                permission_level=request.permission_level,
            )
        except (ValueError, TypeError, RuntimeError):
            return self._failed(
                request,
                history,
                "EXTRACTION_VALIDATION_FAILED",
                retrieval.trace,
            )
        history += (IngestState.EXTRACTED,)
        self._progress(request, history)

        page_content = _render_extraction(request.source.title, extraction)
        history += (IngestState.VALIDATED,)
        self._progress(request, history)
        try:
            committed = self._store.commit(
                request.source,
                chunks,
                pages={
                    f"{request.source.kind.value}/{identity.extraction_key}.md": page_content
                },
                method_cards={},
                extraction_identity=identity,
            )
        except (OSError, ValueError):
            return self._failed(request, history, "STORAGE_COMMIT_FAILED", retrieval.trace)

        history += (IngestState.COMMITTED,)
        self._progress(request, history)
        return IngestResult(
            request_id=request.request_id,
            source_id=request.source.source_id,
            state=IngestState.COMMITTED,
            state_history=history,
            ingest_id=committed.ingest_id,
            duplicate=not committed.created,
            retrieval_trace=retrieval.trace,
        )

    def _progress(self, request: IngestRequest, history: tuple[IngestState, ...]) -> None:
        self._store.record_progress(
            request.request_id,
            IngestRecord(
                ingest_id=request.request_id,
                source_id=request.source.source_id,
                state=history[-1],
                state_history=history,
            ),
        )

    def _failed(
        self,
        request: IngestRequest,
        history: tuple[IngestState, ...],
        code: str,
        trace: RetrievalTrace | None = None,
    ) -> IngestResult:
        failed_history = (*history, IngestState.FAILED)
        self._store.record_progress(
            request.request_id,
            IngestRecord(
                ingest_id=request.request_id,
                source_id=request.source.source_id,
                state=IngestState.FAILED,
                state_history=failed_history,
                failure_code=code,
            ),
        )
        return IngestResult(
            request_id=request.request_id,
            source_id=request.source.source_id,
            state=IngestState.FAILED,
            state_history=failed_history,
            failure_code=code,
            retrieval_trace=trace,
        )

    def _terminal(
        self,
        request: IngestRequest,
        history: tuple[IngestState, ...],
        state: IngestState,
    ) -> IngestResult:
        self._store.record_progress(
            request.request_id,
            IngestRecord(
                ingest_id=request.request_id,
                source_id=request.source.source_id,
                state=state,
                state_history=history,
                failure_code=state.value.upper(),
            ),
        )
        return IngestResult(
            request_id=request.request_id,
            source_id=request.source.source_id,
            state=state,
            state_history=history,
            failure_code=state.value.upper(),
        )


_SUCCESS_HISTORY = (
    IngestState.PARSED,
    IngestState.INDEXED,
    IngestState.EXTRACTED,
    IngestState.VALIDATED,
    IngestState.COMMITTED,
)


def _knowledge_source_from_asset(asset: SourceAssetRecord) -> KnowledgeSource:
    metadata = asset.metadata
    return KnowledgeSource(
        source_id=metadata.source_id,
        logical_source_id=metadata.source_id,
        kind=metadata.kind,
        title=metadata.title,
        content_hash=metadata.content_hash,
        evidence_grade=metadata.evidence_grade,
        access_scope=metadata.access_scope,
        allow_external_processing=False,
        url=metadata.url,
        accessed_at=metadata.accessed_at,
        software=metadata.software,
        software_version=metadata.software_version,
    )


def _render_extraction(title: str, extraction: BaseModel) -> str:
    payload = extraction.model_dump(mode="json")
    sections = [f"# {title}", "", "## Extracted knowledge", ""]
    for key, value in payload.items():
        label = key.replace("_", " ").title()
        sections.extend((f"### {label}", ""))
        if isinstance(value, list):
            sections.extend(f"- {item}" for item in value)
        elif isinstance(value, dict):
            sections.extend(("```json", json.dumps(value, ensure_ascii=False, indent=2), "```"))
        else:
            sections.append(str(value))
        sections.append("")
    return "\n".join(sections)
