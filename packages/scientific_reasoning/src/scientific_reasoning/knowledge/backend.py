"""Read-only local knowledge backend and vendor-neutral reasoning service."""

from __future__ import annotations

import hashlib
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from pydantic import AwareDatetime, Field

from ..models import (
    AccessScope,
    AcquisitionMethod,
    ContentKind,
    EvidenceLicense,
    EvidenceRef,
    EvidenceStatement,
    KnowledgeGap,
    KnowledgeScope,
    ReasoningRequest,
    ReasoningResult,
    RedistributionPolicy,
    SourceType,
    StrictContract,
)
from ..port import KnowledgeHealthResult, KnowledgeHealthStatus
from .health import inspect_knowledge_health
from .index import KnowledgeIndex
from .retrieval import RetrievalTrace


class LocalKnowledgeHit(StrictContract):
    page_id: str
    title: str
    locator: str
    content_hash: str
    excerpt: str
    source_type: SourceType
    retrieved_at: AwareDatetime
    score: float = Field(ge=0)


class LocalKnowledgeBackend:
    def __init__(
        self, roots: tuple[Path, ...], *, index_path: Path | None = None
    ) -> None:
        self._roots = roots
        if index_path is None:
            identity = hashlib.sha256(
                "|".join(str(root.resolve()) for root in roots).encode()
            ).hexdigest()[:24]
            index_path = (
                Path(tempfile.gettempdir())
                / "llm-materials-knowledge-index"
                / f"{identity}.sqlite3"
            )
        self._index = KnowledgeIndex(roots, index_path)
        self._last_trace: RetrievalTrace | None = None

    @property
    def roots(self) -> tuple[Path, ...]:
        return self._roots

    @property
    def index_path(self) -> Path:
        return self._index.index_path

    @property
    def last_trace(self) -> RetrievalTrace | None:
        return self._last_trace

    def search(
        self,
        query: str,
        scope: KnowledgeScope,
        *,
        limit: int,
        max_chunks: int | None = None,
        max_characters: int = 8000,
    ) -> tuple[LocalKnowledgeHit, ...]:
        self._index.refresh()
        result = self._index.search(
            query,
            topic_paths=scope.topic_paths,
            allowed_source_types=scope.allowed_source_types,
            top_k=limit,
            max_chunks=max_chunks or limit,
            max_characters=max_characters,
        )
        self._last_trace = result.trace
        now = datetime.now(UTC)
        return tuple(
            LocalKnowledgeHit(
                page_id=hit.page_id,
                title=hit.title,
                locator=f"knowledge://local/{hit.relative_path}",
                content_hash=hit.content_hash,
                excerpt=hit.chunk.text,
                source_type=hit.source_type,
                retrieved_at=now,
                score=hit.score,
            )
            for hit in result.hits
        )


class ScientificKnowledgeBase:
    def __init__(self, backend: LocalKnowledgeBackend) -> None:
        self._backend = backend

    def search(self, query: str, scope: KnowledgeScope) -> tuple[EvidenceRef, ...]:
        hits = self._backend.search(query, scope, limit=50)
        return tuple(
            _evidence(hit, scope)
            for hit in hits
            if hit.source_type in scope.allowed_source_types
        )

    def reason(self, request: ReasoningRequest) -> ReasoningResult:
        hits = self._backend.search(
            request.question,
            request.knowledge_scope,
            limit=request.budget.max_search_hits,
        )
        permitted = tuple(
            hit
            for hit in hits
            if hit.source_type in request.knowledge_scope.allowed_source_types
        )
        evidence = tuple(_evidence(hit, request.knowledge_scope) for hit in permitted)
        if not evidence:
            return ReasoningResult(
                result_id=_result_id(request.request_id, ()),
                knowledge_gaps=(
                    KnowledgeGap(
                        code="NO_KNOWLEDGE_FOUND",
                        description="No local knowledge matched the approved scope and query.",
                    ),
                ),
            )
        observations = tuple(
            EvidenceStatement(statement=hit.excerpt, evidence_ids=(ref.evidence_id,))
            for hit, ref in zip(permitted, evidence, strict=True)
        )
        return ReasoningResult(
            result_id=_result_id(
                request.request_id, tuple(item.evidence_id for item in evidence)
            ),
            observations=observations,
            evidence_refs=evidence,
        )

    def health(self, scope: KnowledgeScope) -> KnowledgeHealthResult:
        del scope
        reports = [inspect_knowledge_health(root) for root in self._backend.roots]
        metric_names = {name for report in reports for name in report.metrics}
        metrics: dict[str, str | int | float | bool | None] = {
            name: sum(report.metrics.get(name, 0) for report in reports)
            for name in metric_names
        }
        degraded = any(
            value
            for name, value in metrics.items()
            if name not in {"pages"}
        )
        return KnowledgeHealthResult(
            status=(
                KnowledgeHealthStatus.DEGRADED
                if degraded
                else KnowledgeHealthStatus.HEALTHY
            ),
            metrics=metrics,
        )


def _evidence(hit: LocalKnowledgeHit, scope: KnowledgeScope) -> EvidenceRef:
    return EvidenceRef(
        evidence_id=f"knowledge:{hit.page_id}",
        project_id=scope.project_id,
        source_type=hit.source_type,
        title=hit.title,
        locator=hit.locator,
        content_hash=hit.content_hash,
        license=EvidenceLicense(
            identifier="local-project-knowledge",
            redistribution=RedistributionPolicy.PROHIBITED,
        ),
        access_scope=AccessScope.PROJECT_PRIVATE,
        content_kind=ContentKind.EXCERPT,
        acquisition_method=AcquisitionMethod.LOCAL_INDEXED,
        allow_external_processing=False,
        excerpt_ref=f"{hit.locator}#excerpt",
        retrieved_at=hit.retrieved_at,
    )


def _result_id(request_id: str, evidence_ids: tuple[str, ...]) -> str:
    digest = hashlib.sha256("|".join((request_id, *evidence_ids)).encode()).hexdigest()
    return f"reasoning:{digest[:24]}"
