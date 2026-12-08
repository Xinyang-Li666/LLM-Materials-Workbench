"""Layered retrieval contracts and fixtures. Real adapters are deferred to P1 and later."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from itertools import islice
from typing import Literal, Protocol

from .evidence import EvidenceRef, KnowledgeError, _check_count, _check_text


@dataclass(frozen=True, slots=True)
class RetrievalNeed:
    """A bounded search in one project. The threshold counts unique confirmed references."""

    query: str
    project_id: str
    limit: int = 10
    min_confirmed: int | None = None
    source: str | None = None
    since: datetime | None = None
    as_of: datetime | None = None

    def __post_init__(self) -> None:
        _check_text(self.query, "query")
        _check_text(self.project_id, "project ID")
        _check_count(self.limit, "limit")
        if self.min_confirmed is not None:
            _check_count(self.min_confirmed, "min_confirmed")
            if self.min_confirmed > self.limit:
                raise KnowledgeError("INVALID_PARAMETER", "min_confirmed exceeds limit")


@dataclass(frozen=True, slots=True)
class KnowledgePage:
    """A versioned wiki conclusion with confirmation state and source fingerprints."""

    page_id: str
    version: int
    status: Literal["draft", "confirmed", "archived"]
    evidence: tuple[EvidenceRef, ...]
    conclusion: str = ""
    project_id: str = field(kw_only=True)

    def __post_init__(self) -> None:
        _check_text(self.page_id, "knowledge page ID")
        _check_text(self.project_id, "project ID")
        _check_count(self.version, "knowledge page version")
        if self.status not in ("draft", "confirmed", "archived"):
            raise KnowledgeError("INVALID_PARAMETER", "invalid knowledge page status")
        if self.status == "confirmed" and not self.evidence:
            raise KnowledgeError("INVALID_PARAMETER", "confirmed knowledge page needs evidence")


@dataclass(frozen=True, slots=True)
class RecallHit:
    """A ranked reference to either a literature fragment or a memory event."""

    source: Literal["literature", "memory"]
    evidence: EvidenceRef
    project_id: str = field(kw_only=True)
    hit_source: str | None = None
    source_refs: tuple[EvidenceRef, ...] = ()
    revision: int | None = None
    char_range: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        _check_text(self.project_id, "project ID")
        if self.source not in ("literature", "memory"):
            raise KnowledgeError("INVALID_PARAMETER", "invalid recall source")
        if self.revision is not None:
            _check_count(self.revision, "index revision")


@dataclass(frozen=True, slots=True)
class RetrievedEvidence:
    """A ranked evidence reference retaining the layer and its source provenance."""

    layer: Literal["confirmed", "literature", "memory"]
    ref: EvidenceRef
    page_id: str | None = None
    page_version: int | None = None
    hit_source: str | None = None
    source_refs: tuple[EvidenceRef, ...] = ()
    char_range: tuple[int, int] | None = None


class ActiveLiterature(Protocol):
    def active_revision(self, project_id: str, sha256: str) -> int | None:
        """Read the active index revision for this source digest and project."""
        ...


class ConfirmationLayer(Protocol):
    """Bounded knowledge-page lookup within the requested project."""

    def search(self, need: RetrievalNeed) -> Iterable[KnowledgePage]:
        """Yield at most need.limit ranked pages using bounded probe and expansion."""
        ...


class RecallLayer(Protocol):
    """Bounded joint recall from the literature and memory sources."""

    def search(self, need: RetrievalNeed) -> Iterable[RecallHit]:
        """Yield at most need.limit ranked hits in the requested project."""
        ...


class InMemoryConfirmation:
    """Confirmation-layer fixture keyed by the full retrieval need."""

    def __init__(self, pages: Mapping[RetrievalNeed, Sequence[KnowledgePage]]) -> None:
        self._pages = {need: tuple(items) for need, items in pages.items()}

    def search(self, need: RetrievalNeed) -> tuple[KnowledgePage, ...]:
        """Return the bounded page fixture for this need."""
        return self._pages.get(need, ())[: need.limit]


class InMemoryRecall:
    """Recall-layer fixture keyed by the full retrieval need."""

    def __init__(self, hits: Mapping[RetrievalNeed, Sequence[RecallHit]]) -> None:
        self._hits = {need: tuple(items) for need, items in hits.items()}

    def search(self, need: RetrievalNeed) -> tuple[RecallHit, ...]:
        """Return the bounded recall fixture for this need."""
        return self._hits.get(need, ())[: need.limit]


class Retriever:
    """Coordinate confirmation-first retrieval in one reference format."""

    def __init__(
        self,
        confirmation: ConfirmationLayer,
        recall: RecallLayer | None,
        *,
        active_literature: ActiveLiterature | None = None,
    ) -> None:
        self._confirmation = confirmation
        self._recall = recall
        self._active_literature = active_literature

    def retrieve(self, need: RetrievalNeed) -> list[RetrievedEvidence]:
        """Return ranked evidence, filling gaps with recall in the same project."""
        refs: dict[EvidenceRef, RetrievedEvidence] = {}
        for page in islice(self._confirmation.search(need), need.limit):
            if page.project_id == need.project_id and page.status == "confirmed":
                for evidence in page.evidence:
                    refs.setdefault(
                        evidence,
                        RetrievedEvidence("confirmed", evidence, page.page_id, page.version),
                    )
                    if len(refs) == need.limit:
                        return list(refs.values())
        threshold = need.limit if need.min_confirmed is None else need.min_confirmed
        if len(refs) < threshold and self._recall is not None:
            active: dict[str, int | None] = {}
            for hit in islice(self._recall.search(need), need.limit):
                if hit.project_id != need.project_id:
                    continue
                if hit.source == "literature":
                    if self._active_literature is not None:
                        digest = hit.evidence.sha256
                        if digest not in active:
                            active[digest] = self._active_literature.active_revision(
                                need.project_id, digest
                            )
                        if active[digest] is None or hit.revision != active[digest]:
                            continue
                    elif hit.revision is not None:
                        continue
                refs.setdefault(
                    hit.evidence,
                    RetrievedEvidence(
                        hit.source,
                        hit.evidence,
                        hit_source=hit.hit_source or hit.source,
                        source_refs=hit.source_refs,
                        char_range=hit.char_range,
                    ),
                )
                if len(refs) == need.limit:
                    break
        return list(refs.values())
