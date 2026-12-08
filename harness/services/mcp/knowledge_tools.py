"""P0-05 A2 knowledge reads through the confirmation and recall layers."""

import sqlite3
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import islice, zip_longest
from pathlib import Path
from threading import Lock
from typing import Generic, TypeVar

from llm_materials.knowledge.contracts import canonical_sha256

from ..knowledge.evidence import EvidenceRef, KnowledgeError
from ..knowledge.memory import MemoryQuery, MemoryStore, TiMemAdapter
from ..knowledge.retrieval import (
    ActiveLiterature,
    ConfirmationLayer,
    KnowledgePage,
    RecallHit,
    RecallLayer,
    RetrievalNeed,
    Retriever,
)
from . import (
    CallContext,
    Capability,
    Json,
    ProjectAccess,
    Rejection,
    receipt,
    require_fields,
    require_ref,
    require_version,
    scoped_path,
)

SEARCH = "materials.knowledge.search"
CAPABILITIES = {SEARCH: Capability("knowledge", "knowledge:read")}
_MAX_RESULTS = 100
_IDENTITY_FIELDS = {"actor", "principal_role", "role", "session_id", "workspace_id", "project_id"}
_KNOWLEDGE_ERRORS = {
    "INVALID_PARAMETER",
    "EVIDENCE_UNAVAILABLE",
    "RESOURCE_NOT_FOUND",
    "ACCESS_DENIED",
    "CAPABILITY_UNAVAILABLE",
    "NATIVE_FAILED",
    "DIGEST_MISMATCH",
}


@dataclass(frozen=True, slots=True)
class KnowledgeScope:
    """Host-bound project sources and per-caller permission policies."""

    artifact_root: Path
    confirmation: ConfirmationLayer | None
    literature: RecallLayer | None
    memory: MemoryStore | None
    allow_reference: Callable[[EvidenceRef, CallContext], bool]
    allow_search: Callable[[str, str | None, CallContext], bool]
    active_literature: ActiveLiterature | None = None

    # Literature adapters consume the EvidenceRef and offsets from chunking. The
    # live adapter binds active project/source collections in Qdrant (127.0.0.1:6333)
    # and embeds queries with the installed offline BGE-M3. TiMemAdapter consumes
    # MemoryStore, whose live implementation binds TiMem to PostgreSQL (:5432),
    # Neo4j Bolt (:7687), Redis (:6379) and the local Qdrant service.


T = TypeVar("T", KnowledgePage, RecallHit)


class _BoundedLayer(Generic[T]):
    """Filter within a bounded backend window and retain lookahead evidence."""

    def __init__(
        self, read: Callable[[RetrievalNeed], Iterable[T]], allowed: Callable[[T], bool]
    ) -> None:
        self._read = read
        self._allowed = allowed
        self.truncated = False

    def search(self, need: RetrievalNeed) -> tuple[T, ...]:
        window = need.limit + 1
        items = tuple(islice(self._read(replace(need, limit=window)), window))
        allowed = tuple(item for item in items if self._allowed(item))
        # The backend window may hide more accessible matches even when part of
        # the observed window was excluded by permissions or revision checks.
        self.truncated = len(items) == window
        return allowed[: need.limit]


def _joint_recall(
    readers: list[Callable[[RetrievalNeed], Iterable[RecallHit]]],
    need: RetrievalNeed,
) -> Iterable[RecallHit]:
    """Interleave ranked sources deterministically within one joint recall window."""
    streams = [islice(read(need), need.limit) for read in readers]
    for rank in zip_longest(*streams):
        yield from (hit for hit in rank if hit is not None)


@dataclass(frozen=True, slots=True)
class _ReadResult:
    request_digest: str
    scope: KnowledgeScope
    response: Json
    references: tuple[EvidenceRef, ...]


class KnowledgeTools:
    """Offline adapter. The host supplies authenticated context and project bindings."""

    def __init__(
        self, access: ProjectAccess, sources: dict[tuple[str, str], KnowledgeScope]
    ) -> None:
        self._access, self._sources = access, sources
        # Deployment can replace this process-local snapshot cache with an
        # authorized receipt reader and the retention window established at H2.
        self._completed: dict[tuple, _ReadResult] = {}
        self._lock = Lock()

    def discover(self, context: CallContext) -> list[Json]:
        """List the candidate ID visibly bound for this authenticated caller."""
        if (
            context.revoked
            or context.expires_at <= self._access.clock()
            or not CAPABILITIES[SEARCH].visible(context)
            or (context.workspace_id, context.project_id) not in self._sources
        ):
            return []
        return [
            {
                "capability_id": SEARCH,
                "contract_version": 1,
                "tool_name": None,
                "tool_version": None,
                "availability": "candidate",
                "evidence_ref": "harness/contracts/mcp-tool-contracts.md",
            }
        ]

    def call(self, request: Json, context: CallContext) -> Json:
        try:
            binding, deadline = self._access.authorize(request, context, CAPABILITIES)
            scope = self._sources.get((binding["workspace_id"], binding["project_id"]))
            if scope is None:
                raise Rejection("CAPABILITY_UNAVAILABLE", "knowledge:binding")
            scoped_path(scope.artifact_root, Path(binding["authoritative_project_root"]))
            view, query, version = self._parse(request["input"])
            key = (
                context.workspace_id,
                context.project_id,
                binding["binding_ref"],
                context.session_id,
                context.instance_id,
                context.principal_role,
                request["request_id"],
            )
            if view == "search":
                need, collection = self._search_scope(query, context, scope)
            else:
                ref = EvidenceRef.from_dict(query["evidence_ref"])
                if version is not None and version != ref.version:
                    raise Rejection("RESOURCE_NOT_FOUND", "knowledge:source-version")
            request_digest = canonical_sha256([view, query, version])

            with self._lock:
                self._access.check_deadline(deadline)
                prior = self._completed.get(key)
                if prior is not None:
                    if prior.request_digest != request_digest:
                        raise Rejection("ACTION_CONFLICT", "knowledge:request-binding")
                    if prior.scope is not scope:
                        raise Rejection("ACCESS_DENIED", "knowledge:source-binding")
                    if view != "share_scope":
                        if not all(scope.allow_reference(ref, context) for ref in prior.references):
                            raise Rejection("ACCESS_DENIED", "knowledge:reference-scope")
                        if view == "resolve":
                            ref.resolve(scope.artifact_root)
                        return {**deepcopy(prior.response), "status": "replayed"}
                    # A share check always reflects current permissions.

                if view == "search":
                    result, references = self._search(need, collection, scope, context)
                elif view == "resolve":
                    if not scope.allow_reference(ref, context):
                        raise Rejection("ACCESS_DENIED", "knowledge:reference-scope")
                    ref.resolve(scope.artifact_root)
                    result, references = {"evidence_ref": ref.to_dict()}, (ref,)
                else:
                    result, references = {"in_scope": bool(scope.allow_reference(ref, context))}, ()
                if deadline <= self._access.clock():
                    raise TimeoutError
                result["version"] = (ref.version or 1) if view == "resolve" else 1
                summary_ref = "mcp:knowledge/summary/" + canonical_sha256(
                    [*key, request_digest, result]
                )
                result["resource_ref"] = summary_ref
                answer = receipt(request, result=result, summary_ref=summary_ref)
                if view == "share_scope" and prior is not None and prior.response == answer:
                    answer["status"] = "replayed"
                self._completed[key] = _ReadResult(
                    request_digest, scope, deepcopy({**answer, "status": "succeeded"}), references
                )
                return answer
        except Rejection as exc:
            return receipt(request, status=exc.status, error=exc.error)
        except KnowledgeError as exc:
            code = exc.code if exc.code in _KNOWLEDGE_ERRORS else "NATIVE_FAILED"
            status = (
                "rejected"
                if code
                in {
                    "INVALID_PARAMETER",
                    "ACCESS_DENIED",
                    "CAPABILITY_UNAVAILABLE",
                    "RESOURCE_NOT_FOUND",
                }
                else "failed"
            )
            return receipt(
                request, status=status, error=Rejection(code, "knowledge:evidence").error
            )
        except TimeoutError:
            error = Rejection("RECONCILIATION_REQUIRED", "knowledge:original-result").error
            return receipt(request, status="unknown", error=error)
        except (OSError, sqlite3.Error):
            error = Rejection("EVIDENCE_UNAVAILABLE", "knowledge:source").error
            return receipt(request, status="failed", error=error)
        except (TypeError, ValueError):
            error = Rejection("NATIVE_FAILED", "knowledge:source-result").error
            return receipt(request, status="failed", error=error)

    @staticmethod
    def _parse(data: Json) -> tuple[str, Json, int | None]:
        require_fields(data, {"view", "query_scope"}, {"version"})
        view, query = data["view"], data["query_scope"]
        if view not in ("search", "resolve", "share_scope") or not isinstance(query, dict):
            raise Rejection("INVALID_PARAMETER", "knowledge:read-view")
        if _IDENTITY_FIELDS & query.keys():
            raise Rejection("ACCESS_DENIED", "credential:caller-asserted-identity")
        version = (
            require_version(data["version"], "knowledge:version") if "version" in data else None
        )
        if view == "search":
            require_fields(
                query,
                {"query"},
                {"limit", "min_confirmed", "collection", "source", "since", "as_of"},
            )
            if version not in (None, 1):
                raise Rejection("RESOURCE_NOT_FOUND", "knowledge:search-version")
        else:
            require_fields(query, {"evidence_ref"})
        return view, query, version

    @staticmethod
    def _search_scope(
        data: Json, context: CallContext, scope: KnowledgeScope
    ) -> tuple[RetrievalNeed, str]:
        query = data["query"]
        if not isinstance(query, str) or not query.strip() or len(query) > 4096 or "\x00" in query:
            raise Rejection("INVALID_PARAMETER", "knowledge:query")
        collection = data.get("collection", "all")
        if collection not in ("all", "literature", "memory"):
            raise Rejection("INVALID_PARAMETER", "knowledge:collection")
        limit = require_version(data.get("limit", 10), "knowledge:limit")
        if limit > _MAX_RESULTS:
            raise Rejection("INVALID_PARAMETER", "knowledge:limit")
        threshold = require_version(data.get("min_confirmed", limit), "knowledge:min-confirmed")
        source = require_ref(data["source"], "knowledge:source") if "source" in data else None
        if collection == "all" and source is not None:
            raise Rejection("INVALID_PARAMETER", "knowledge:source-collection")
        since, as_of = (
            _query_time(data[key]) if key in data else None for key in ("since", "as_of")
        )
        if since is not None and as_of is not None and since > as_of:
            raise Rejection("INVALID_PARAMETER", "knowledge:time-range")
        for name in ("literature", "memory") if collection == "all" else (collection,):
            if not scope.allow_search(name, source, context):
                raise Rejection("ACCESS_DENIED", "knowledge:search-scope")
        need = RetrievalNeed(query, context.project_id, limit, threshold, source, since, as_of)
        if collection == "memory":
            MemoryQuery(need.project_id, query, source, since, as_of, limit)
        return need, collection

    @staticmethod
    def _search(
        need: RetrievalNeed,
        collection: str,
        scope: KnowledgeScope,
        context: CallContext,
    ) -> tuple[Json, tuple[EvidenceRef, ...]]:
        def allowed(refs: Iterable[EvidenceRef]) -> bool:
            for ref in refs:
                if not isinstance(ref, EvidenceRef):
                    raise Rejection("NATIVE_FAILED", "knowledge:backend-reference", status="failed")
                if not scope.allow_reference(ref, context):
                    return False
            return True

        def allow_page(page: KnowledgePage) -> bool:
            return (
                page.project_id == need.project_id
                and page.status == "confirmed"
                and allowed(page.evidence)
            )

        confirmation = scope.confirmation if collection != "memory" else None
        readers = []
        if collection != "memory":
            if scope.literature is not None:
                readers.append((scope.literature, "literature"))
            elif confirmation is None:
                raise Rejection("CAPABILITY_UNAVAILABLE", "knowledge:literature-backend")
        if collection != "literature":
            if scope.memory is None:
                raise Rejection("CAPABILITY_UNAVAILABLE", "knowledge:memory-backend")
            readers.append((TiMemAdapter(scope.memory), "memory"))
        pages = _BoundedLayer(confirmation.search if confirmation else lambda _: (), allow_page)
        limited = False

        def read_recall(request_need: RetrievalNeed) -> Iterable[RecallHit]:
            def read(layer: RecallLayer, kind: str, window: RetrievalNeed) -> tuple[RecallHit, ...]:
                nonlocal limited
                hits = tuple(islice(layer.search(window), window.limit))
                limited |= len(hits) == window.limit
                return tuple(
                    hit
                    for hit in hits
                    if hit.project_id == need.project_id
                    and hit.source == kind
                    and allowed((hit.evidence, *hit.source_refs))
                )

            return _joint_recall(
                [
                    lambda window, layer=layer, kind=kind: read(layer, kind, window)
                    for layer, kind in readers
                ],
                request_need,
            )

        recall = _BoundedLayer(read_recall, lambda _: True) if readers else None
        matches = Retriever(pages, recall, active_literature=scope.active_literature).retrieve(
            replace(need, limit=need.limit + 1)
        )
        truncated = (
            len(matches) > need.limit
            or pages.truncated
            or limited
            or (recall is not None and recall.truncated)
        )
        selected = matches[: need.limit]
        hits, references = [], []
        for hit in selected:
            entry = {"layer": hit.layer, "ref": hit.ref.to_dict()}
            if hit.page_id is not None:
                entry.update(
                    page_id=require_ref(hit.page_id, "knowledge:page-id"),
                    page_version=hit.page_version,
                )
            if hit.hit_source is not None:
                entry["hit_source"] = require_ref(hit.hit_source, "knowledge:hit-source")
            if hit.source_refs:
                entry["source_refs"] = [ref.to_dict() for ref in hit.source_refs]
            if hit.char_range is not None:
                start, end = hit.char_range
                require_version(start, "knowledge:chunk-start", minimum=0)
                require_version(end, "knowledge:chunk-end", minimum=start + 1)
                entry["char_range"] = [start, end]
            hits.append(entry)
            references.extend((hit.ref, *hit.source_refs))
        return {
            "operation_status": "ok" if selected or truncated else "no_match",
            "data_status": "truncated" if truncated else "complete" if selected else "empty",
            "matched_records": None if truncated else len(hits),
            "returned_records": len(hits),
            "hits": hits,
        }, tuple(dict.fromkeys(references))


def _query_time(value: object) -> datetime:
    try:
        stamp = datetime.fromisoformat(value)
        if stamp.utcoffset() is not None:
            return stamp
    except (TypeError, ValueError):
        pass
    raise Rejection("INVALID_PARAMETER", "knowledge:time")
