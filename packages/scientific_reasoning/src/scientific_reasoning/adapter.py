"""SciCrucible adapter implementing the vendor-neutral reasoning port."""

from __future__ import annotations

from hashlib import sha256
from typing import Literal, Protocol

from pydantic import AwareDatetime

from .models import (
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
    ToolError,
)
from .port import KnowledgeHealthResult, KnowledgeHealthStatus


class SciCrucibleToolError(StrictContract):
    operation: str
    code: str
    message: str
    retryable: bool


class SciCrucibleHit(StrictContract):
    page_id: str
    page_kind: Literal["concept", "method", "literature"]
    title: str
    locator: str
    content_hash: str
    excerpt_ref: str
    retrieved_at: AwareDatetime


class SciCrucibleStatement(StrictContract):
    statement: str
    evidence_ids: tuple[str, ...]


class SciCrucibleSearchPayload(StrictContract):
    hits: tuple[SciCrucibleHit, ...] = ()
    errors: tuple[SciCrucibleToolError, ...] = ()


class SciCrucibleReasoningPayload(StrictContract):
    observations: tuple[SciCrucibleStatement, ...] = ()
    supported_interpretations: tuple[SciCrucibleStatement, ...] = ()
    hypotheses: tuple[SciCrucibleStatement, ...] = ()
    conflicts: tuple[SciCrucibleStatement, ...] = ()
    knowledge_gaps: tuple[str, ...] = ()
    errors: tuple[SciCrucibleToolError, ...] = ()


class SciCrucibleHealthPayload(StrictContract):
    metrics: dict[str, str | int | float | bool | None]
    errors: tuple[SciCrucibleToolError, ...] = ()


class SciCrucibleBackend(Protocol):
    def search(
        self, query: str, topic_paths: tuple[str, ...], limit: int
    ) -> SciCrucibleSearchPayload: ...

    def reason(
        self, question: str, evidence_ids: tuple[str, ...]
    ) -> SciCrucibleReasoningPayload: ...

    def health(self, topic_paths: tuple[str, ...]) -> SciCrucibleHealthPayload: ...


_SOURCE_TYPES = {
    "concept": SourceType.KNOWLEDGE_CONCEPT,
    "method": SourceType.KNOWLEDGE_METHOD,
    "literature": SourceType.KNOWLEDGE_LITERATURE,
}


class SciCrucibleAdapter:
    """Legacy compatibility adapter; new orchestration uses the generic knowledge port."""

    def __init__(self, backend: SciCrucibleBackend) -> None:
        self._backend = backend

    def search(self, query: str, scope: KnowledgeScope) -> tuple[EvidenceRef, ...]:
        payload = self._backend.search(query, scope.topic_paths, 50)
        return self._map_hits(payload.hits, scope)

    def reason(self, request: ReasoningRequest) -> ReasoningResult:
        scope = request.knowledge_scope
        search = self._backend.search(
            request.question, scope.topic_paths, request.budget.max_search_hits
        )
        approved_hits = tuple(
            hit
            for hit in search.hits
            if _SOURCE_TYPES[hit.page_kind] in scope.allowed_source_types
        )
        evidence = self._map_hits(approved_hits, scope)
        search_errors = tuple(self._map_error(item) for item in search.errors)
        if search_errors:
            return self._result(
                request,
                evidence=evidence,
                gaps=(
                    KnowledgeGap(
                        code="KNOWLEDGE_TOOL_UNAVAILABLE",
                        description="Knowledge search did not complete successfully.",
                    ),
                ),
                errors=search_errors,
            )
        if not evidence:
            return self._result(
                request,
                evidence=(),
                gaps=(
                    KnowledgeGap(
                        code="NO_KNOWLEDGE_FOUND",
                        description="No knowledge matched the approved scope and query.",
                    ),
                ),
            )

        raw = self._backend.reason(
            request.question, tuple(item.page_id for item in approved_hits)
        )
        page_to_evidence = {
            hit.page_id: mapped.evidence_id
            for hit, mapped in zip(approved_hits, evidence, strict=True)
        }
        errors = [self._map_error(item) for item in raw.errors]

        def statements(
            items: tuple[SciCrucibleStatement, ...],
        ) -> tuple[EvidenceStatement, ...]:
            mapped: list[EvidenceStatement] = []
            for item in items:
                if not item.evidence_ids or not set(item.evidence_ids) <= page_to_evidence.keys():
                    errors.append(
                        ToolError(
                            operation="reason",
                            code="UNBOUND_EVIDENCE_REFERENCE",
                            message=f"Statement references unknown evidence: {item.statement}",
                            retryable=False,
                        )
                    )
                    continue
                mapped.append(
                    EvidenceStatement(
                        statement=item.statement,
                        evidence_ids=tuple(page_to_evidence[value] for value in item.evidence_ids),
                    )
                )
            return tuple(mapped)

        return self._result(
            request,
            evidence=evidence,
            observations=statements(raw.observations),
            interpretations=statements(raw.supported_interpretations),
            hypotheses=statements(raw.hypotheses),
            conflicts=statements(raw.conflicts),
            gaps=tuple(
                KnowledgeGap(code="BACKEND_REPORTED_GAP", description=item)
                for item in raw.knowledge_gaps
            ),
            errors=tuple(errors),
        )

    def health(self, scope: KnowledgeScope) -> KnowledgeHealthResult:
        payload = self._backend.health(scope.topic_paths)
        errors = tuple(self._map_error(item) for item in payload.errors)
        status = KnowledgeHealthStatus.DEGRADED if errors else KnowledgeHealthStatus.HEALTHY
        return KnowledgeHealthResult(
            status=status, metrics=payload.metrics, tool_errors=errors
        )

    @staticmethod
    def _map_hits(
        hits: tuple[SciCrucibleHit, ...], scope: KnowledgeScope
    ) -> tuple[EvidenceRef, ...]:
        evidence: list[EvidenceRef] = []
        for hit in hits:
            source_type = _SOURCE_TYPES[hit.page_kind]
            if source_type not in scope.allowed_source_types:
                continue
            evidence.append(
                EvidenceRef(
                    evidence_id=f"scicrucible:{hit.page_id}",
                    project_id=scope.project_id,
                    source_type=source_type,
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
                    excerpt_ref=hit.excerpt_ref,
                    retrieved_at=hit.retrieved_at,
                )
            )
        return tuple(evidence)

    @staticmethod
    def _map_error(error: SciCrucibleToolError) -> ToolError:
        return ToolError(**error.model_dump())

    @staticmethod
    def _result(
        request: ReasoningRequest,
        *,
        evidence: tuple[EvidenceRef, ...],
        observations: tuple[EvidenceStatement, ...] = (),
        interpretations: tuple[EvidenceStatement, ...] = (),
        hypotheses: tuple[EvidenceStatement, ...] = (),
        conflicts: tuple[EvidenceStatement, ...] = (),
        gaps: tuple[KnowledgeGap, ...] = (),
        errors: tuple[ToolError, ...] = (),
    ) -> ReasoningResult:
        digest = sha256(
            "|".join((request.request_id, *(item.evidence_id for item in evidence))).encode()
        ).hexdigest()[:24]
        return ReasoningResult(
            result_id=f"reasoning:{digest}",
            observations=observations,
            supported_interpretations=interpretations,
            hypotheses=hypotheses,
            conflicts=conflicts,
            knowledge_gaps=gaps,
            evidence_refs=evidence,
            model_records=(),
            tool_errors=errors,
        )
