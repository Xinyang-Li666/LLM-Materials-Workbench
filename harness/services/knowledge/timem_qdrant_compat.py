"""Read-only port for TiMem's legacy dense search call (Qdrant client 1.20).

One port per explicitly bound scratch collection and TiMem owner pair. The trusted
assembler supplies the already-scoped client and a fresh SDK Filter per call. This
port does not configure endpoints, attest collection ownership, or expose lifecycle
or writes; it is not a drop-in replacement for TiMem's whole VectorStore client.
"""

from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Protocol

from .evidence import KnowledgeError


class _Filter(Protocol):
    def model_dump(self, *, mode: str, exclude_none: bool) -> dict[str, Any]: ...


class _Point(Protocol):
    @property
    def payload(self) -> dict[str, Any] | None: ...


class _QueryResponse(Protocol):
    @property
    def points(self) -> list[_Point]: ...


class _QueryClient(Protocol):
    def query_points(
        self,
        *,
        collection_name: str,
        query: list[float],
        query_filter: _Filter,
        limit: int,
        score_threshold: float | None,
        with_payload: bool,
        with_vectors: bool,
    ) -> _QueryResponse: ...


def _concrete(value: object) -> bool:
    return (
        type(value) is str
        and bool(value)
        and value.strip() == value
        and not any(ord(char) < 32 or char in "<>" for char in value)
    )


def _finite(value: object) -> bool:
    if type(value) not in (float, int):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True, slots=True)
class TiMemQdrantSearch:
    """Translate only the installed TiMem VectorStore.search_vectors call shape."""

    _client: _QueryClient = field(repr=False)
    collection_name: str
    user_id: str
    expert_id: str
    vector_size: int

    def __post_init__(self) -> None:
        if (
            not all(
                _concrete(value) for value in (self.collection_name, self.user_id, self.expert_id)
            )
            or type(self.vector_size) is not int
            or self.vector_size < 1
            or not callable(getattr(self._client, "query_points", None))
        ):
            raise KnowledgeError("INVALID_PARAMETER", "explicit TiMem Qdrant scope required")

    def search(
        self,
        *,
        collection_name: str,
        query_vector: list[float],
        limit: int,
        score_threshold: float | None,
        query_filter: _Filter,
        with_payload: bool,
        with_vectors: bool,
    ) -> list[_Point]:
        """Preserve the filter, score threshold, and result order; do not retry."""
        if type(collection_name) is not str or collection_name != self.collection_name:
            raise KnowledgeError("ACCESS_DENIED", "collection is outside the pinned TiMem scope")
        if (
            type(query_vector) is not list
            or len(query_vector) != self.vector_size
            or not all(_finite(value) for value in query_vector)
            or not any(query_vector)
            or type(limit) is not int
            or limit < 1
            or (score_threshold is not None and not _finite(score_threshold))
            or with_payload is not True
            or with_vectors is not True
        ):
            raise KnowledgeError("INVALID_PARAMETER", "unsupported TiMem dense search arguments")
        self._require_owner_filter(query_filter)

        response = self._client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            score_threshold=score_threshold,
            with_payload=with_payload,
            with_vectors=with_vectors,
        )
        points = getattr(response, "points", None)
        if not isinstance(points, list) or len(points) > limit:
            raise KnowledgeError("NATIVE_FAILED", "invalid Qdrant point response")
        for point in points:
            payload = getattr(point, "payload", None)
            if (
                not isinstance(payload, dict)
                or payload.get("user_id") != self.user_id
                or payload.get("expert_id") != self.expert_id
            ):
                raise KnowledgeError(
                    "NATIVE_FAILED", "Qdrant returned a point outside its TiMem scope"
                )
        return points

    def _require_owner_filter(self, query_filter: _Filter) -> None:
        # Never infer a scope from should/nested OR, MatchAny, or a missing filter.
        # Validate the SDK serialization, but pass the original filter unchanged.
        try:
            payload = query_filter.model_dump(mode="python", exclude_none=True)
        except (AttributeError, TypeError, ValueError):
            raise KnowledgeError("ACCESS_DENIED", "explicit TiMem owner filter required") from None
        must = payload.get("must") if isinstance(payload, dict) else None
        if not isinstance(must, list) or not all(
            {"key": key, "match": {"value": value}} in must
            for key, value in (("user_id", self.user_id), ("expert_id", self.expert_id))
        ):
            raise KnowledgeError("ACCESS_DENIED", "explicit TiMem owner filter required")
