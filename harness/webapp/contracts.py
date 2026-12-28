"""Public HTTP projections. Backend exceptions and receipts stay process-local."""

import json
import re
from hashlib import sha256
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat
from starlette.responses import JSONResponse, Response

from harness.services.mcp import Rejection

JSON_LIMIT = 256 * 1024
Coverage = Literal["no_source", "zero_match", "partial", "denied", "ready"]


class Public(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


Id = Annotated[str, Field(min_length=1, max_length=256)]
Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Count = Annotated[int, Field(ge=0)]
Kind = Literal["experiment", "theory", "unknown"]


class Cover(Public):
    status: Coverage
    reason: str | None
    as_of: AwareDatetime | None


class Ref(Public):
    source_id: Id
    version: Id
    sha256: Hash
    locator: str
    source_project: Id | None = None
    source_title: str | None = None
    source_authors: str | None = None
    source_entry_id: Id | None = None


class Target(Public):
    kind: Literal["document", "artifact", "registered_pdf"]
    id: Id
    version: Id
    source_project: Id | None = None
    href: str | None = None


class CatalogMetric(Public):
    unit: Literal[
        "index_entries", "unique_dois", "pdf_files", "notes", "active_memories", "profiles"
    ]
    count: Count | None
    source_id: Id | None


class Category(Public):
    id: Literal["library", "wiki", "memory", "recent", "published", "terms"]
    label: str
    availability: Literal["available", "partial", "unbound", "disabled"]
    counts: list[CatalogMetric]


class Categories(Public):
    categories: list[Category]
    source_projects: list[Id] = Field(default_factory=list)


class Entry(Public):
    id: Id
    category: Literal["library", "wiki", "published"]
    title: str
    version: Id
    topic_id: Id | None
    topic_label: str | None = None
    subdir: str | None
    doi: str | None
    sources: list[Ref]
    pdf_targets: list[Target]
    purpose: Literal["reference", "wiki_reading", "writing_style"]
    metadata_conflict: bool | None = None


class SourceIssue(Public):
    project_id: Id
    reason: Literal["unreadable", "source_changed"]


class LibraryTopic(Public):
    id: Id
    label: Id
    count: Count


class Entries(Public):
    library_topics: list[LibraryTopic] = Field(default_factory=list)
    source_issues: list[SourceIssue] = Field(default_factory=list)
    total_count: Count | None = None
    snapshot: Hash | None
    items: list[Entry]
    source_projects: list[Id] = Field(default_factory=list)
    next_cursor: str | None
    coverage: Cover


class EntryDetail(Public):
    item: Entry
    excerpt: str | None
    refs: list[Ref]
    links: list[Target]
    coverage: Cover


class Deposit(Public):
    id: Id
    name: str
    version: Id
    adoption_ref: Id
    applicability: str
    status: Literal["adopted"]
    source: Ref
    mcp_ref: Id | None


class Run(Public):
    id: Id
    label: str
    observed_at: AwareDatetime | None


class Attempt(Public):
    number: Count
    outcome: str
    at: AwareDatetime | None
    refs: list[Ref]


class CaseScore(Public):
    bank: Id
    case_id: Id
    points: Count
    source: Ref


class Criterion(Public):
    name: str
    passed: bool | None


class Node(Public):
    delivery: str | None = None
    scores: list[CaseScore] = Field(default_factory=list)
    criteria: list[Criterion] = Field(default_factory=list)
    id: Id
    title: str
    kind: Literal["step", "gate", "system"]
    execution_kind: Literal["model", "deterministic", "human"]
    persona: str | None
    tier: Literal["root", "routine", "standard", "expert", "critical", "review"] | None
    permissions_ref: Id | None
    state: Literal["passed", "running", "pending", "waiting_human", "skipped"] | None
    reason: str | None
    attempt: Count | None
    requested_model: str | None
    actual_model: str | None
    observed_at: AwareDatetime | None
    review_item_id: Id | None
    refs: list[Ref]
    history: list[Attempt]


class Edge(Public):
    source: Id = Field(alias="from")
    to: Id
    kind: Literal["forward", "manual_return", "optional"]
    label: str | None


class Graph(Public):
    round_ids: list[str] = Field(default_factory=list)
    selected_round: str | None = None
    discussion_info: str | None = None
    roles: list[str] = Field(default_factory=list)
    design_available: bool = False
    lead_layout: bool = False
    runs: list[Run]
    selected_run_id: Id | None
    snapshot: Hash | None
    coverage: Cover
    nodes: list[Node]
    edges: list[Edge]


class Card(Public):
    id: Id
    run_id: Id
    node_id: Id
    seq: Count
    at: AwareDatetime | None
    role: str
    presentation: Literal["liaison_message", "role_artifact", "system_event"]
    title: str
    summary: str | None
    status: Literal["ok", "partial", "failed"]
    refs: list[Ref]


class Feed(Public):
    run_id: Id
    snapshot: Hash
    items: list[Card]
    next_cursor: str | None
    coverage: Cover


class Topic(Public):
    id: Id
    label: str


class Dataset(Public):
    id: Id
    topic_id: Id
    label: str
    version: Id
    sha256: Hash | None
    source_type: Literal["wiki_csv", "project_records", "theory_md", "project_snapshot"]
    coverage: Cover


class Artifact(Public):
    id: Id
    title: str
    version: Id
    source: Ref
    target: Target | None


class ChartScope(Public):
    id: Id
    conditions: str
    basis: str
    scan_field: Id | None


class Axis(Public):
    id: Id
    label: str
    unit: str | None
    basis: str | None
    conditions: str | None
    numeric: bool
    ordered: bool
    roles: list[Literal["x", "y"]]


class PointRef(Ref):
    parser_version: Id


class Point(Public):
    formula: str | None = None
    citation: str | None = None
    temperature_K: FiniteFloat | None = None
    id: Id
    topic_id: Id
    formula_row_id: Id | None
    x: FiniteFloat
    y: FiniteFloat
    segment: Id
    sources: list[PointRef] = Field(min_length=1)


class Bin(Public):
    lo: FiniteFloat
    hi: FiniteFloat
    count: Count
    fraction: FiniteFloat


class Series(Public):
    id: Id
    kind: Literal["experiment", "theory"]
    label: str
    basis: str | None
    total: Count
    returned: Count
    points: list[Point]
    bins: list[Bin]


class Datasets(Public):
    topics: list[Topic]
    selected_topic_id: Id | None
    datasets: list[Dataset]
    artifacts: list[Artifact]
    coverage: Cover


class Description(Public):
    dataset: Dataset
    fields: list[Axis]
    scopes: list[ChartScope]
    artifacts: list[Artifact]
    coverage: Cover


class ReasonCount(Public):
    reason: str
    count: Count


class Chart(Public):
    mode: Literal["scatter", "trend", "histogram"]
    x: Id
    y: Id
    topic_id: Id
    dataset_id: Id
    version: Id
    scope: ChartScope
    axis_x: Axis
    axis_y: Axis
    coverage: Cover
    matched: Count
    valid: Count
    excluded: list[ReasonCount]
    series: list[Series]
    sampled: bool
    method: str | None


class Value(Public):
    field_id: Id
    raw: str | FiniteFloat | None
    value: FiniteFloat | None
    unit: str | None
    basis: str | None
    qualifier: str | None


class MaterialOrigin(Public):
    physical_page: Annotated[int, Field(ge=1)]
    start: Count
    end: Count
    quote: Annotated[str, Field(min_length=1, max_length=2000)]


class PointDetail(Public):
    id: Id
    topic_id: Id
    formula_row_id: Id | None
    record_id: Id
    kind: Kind
    fields: list[Value]
    sources: list[PointRef]
    review_state: str | None
    origin: MaterialOrigin | None = None


class Binding(Public):
    project_binding_id: str
    generation: int


class Source(Public):
    ref: str
    version: int
    location: str
    request_id: str | None = None


class Figure(Public):
    aid: str
    ordinal: int
    relative_ref: str
    version: int
    size_bytes: int
    digest: str
    image_line: int | None = None
    caption_line: int | None = None


class Item(Public):
    id: str
    text: str
    offset: int
    end_offset: int
    start_line: int | None
    end_line: int | None
    starts_mid_line: bool
    ends_mid_line: bool
    markdown_context: dict[str, bool | str | int | None] | None = None
    page_digest: str
    source_refs: list[Source]


class Metric(Public):
    value: int
    pointer: str
    version: int
    sha256: str
    unit: str = "count"


class Issue(Public):
    status: str
    pointer: str


class Page(Binding):
    ownership_version: int
    server_version: int | None = None
    snapshot_id: str | None = None
    digest: str | None = None
    items: list[Item]
    next_cursor: str | None
    coverage: Coverage
    image_map: list[Figure] | None = None
    metrics: dict[str, Metric] | None = None
    issues: dict[str, Issue] | None = None


class Metadata(Binding):
    id: str
    digest: str
    version: int
    media_type: str
    size_bytes: int
    source_refs: list[Source]


class Evidence(Binding):
    coverage: Coverage
    dataset: str | None = None
    summary_only: bool = True
    matched_records: int | None = None
    returned_records: int | None = None
    operation_status: str | None = None
    native_call_status: str | None = None
    native_receipt_ref: str | None = None
    derived_summary_ref: str | None = None
    source_refs: list[str]
    checked_at: str
    source_time: str | None = None


class Fault(Exception):
    def __init__(self, status, code=None, **public):
        self.status = status
        self.code = (
            code
            or {
                400: "INVALID_PARAMETER",
                401: "SESSION_REQUIRED",
                403: "ACCESS_DENIED",
                404: "NOT_FOUND",
                405: "METHOD_NOT_ALLOWED",
                409: "STALE_READ",
                413: "CONTENT_TOO_LARGE",
                416: "RANGE_NOT_SATISFIABLE",
                429: "RATE_LIMITED",
                503: "SOURCE_UNAVAILABLE",
                504: "SOURCE_TIMEOUT",
            }[status]
        )
        self.public = public

    def response(self):
        if self.status == 416:
            resp = Response(status_code=416, headers={"Accept-Ranges": "none"})
            del resp.headers["content-length"]
            return resp
        body = {"code": self.code, **self.public}
        if self.status in (403, 404):
            body["coverage"] = "denied"
        return JSONResponse(
            body, self.status, headers={"Retry-After": "60"} if self.status == 429 else {}
        )


def mapped(exc, *, object_read=False):
    if isinstance(exc, Fault):
        return Fault(404) if object_read and exc.status == 403 else exc
    if isinstance(exc, Rejection):
        code = exc.error["code"]
        if code in {
            "ACCESS_DENIED",
            "CONTENT_RESTRICTED",
            "CREDENTIAL_UNBOUND",
            "RESOURCE_NOT_FOUND",
        }:
            return Fault(404 if object_read or code == "RESOURCE_NOT_FOUND" else 403)
        if code in {"CONTENT_CHANGED", "BINDING_VERSION_MISMATCH"}:
            return Fault(409)
        if code in {"INVALID_OFFSET", "INVALID_PARAMETER"}:
            return Fault(400)
        if code == "CONTENT_TOO_LARGE":
            return Fault(413)
        if code == "DEADLINE_EXCEEDED":
            return Fault(504)
    return Fault(504 if isinstance(exc, TimeoutError) else 503)


def representation(model):
    response = JSONResponse(model.model_dump(exclude_unset=True))
    if len(response.body) > JSON_LIMIT:
        raise Fault(413)
    return response


def conditional(response, session, selector, header):
    identity = f"{session.project_binding_id}/{session.generation}/{selector}\0".encode()
    tag = '"' + sha256(identity + response.body).hexdigest() + '"'
    response.headers["etag"] = tag
    if header and any(t.strip().removeprefix("W/") in ("*", tag) for t in header.split(",")):
        return Response(
            status_code=304,
            headers={
                k: v
                for k, v in response.headers.items()
                if k not in ("content-length", "content-type")
            },
        )
    return response


# Public free-text fields can contain prose, DOI URLs and scientific units.
# Reject local paths, credential assignments, bearer strings and authenticated URLs.
PRIVATE = re.compile(
    r"(?<![a-z])[a-z]:[\\/]|\\\\|(?:^|[\s=\"'(\x60])/(?![/\s])[\w.~\-]+"
    r"|(?:api[_ -]?key|password|token|secret)\s*[:=]\s*\S"
    r"|\bbearer\s+\S+|-----BEGIN [\w ]*PRIVATE KEY-----|https?://[^\s/]+@"
    r"|\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{16,})",
    re.IGNORECASE,
)


def check_public(value, *, literature_pointers=False):
    if isinstance(value, dict):
        for key, item in value.items():
            if literature_pointers and key == "source_pointer":
                continue
            check_public(key)
            check_public(item, literature_pointers=literature_pointers)
    elif isinstance(value, list):
        for item in value:
            check_public(item, literature_pointers=literature_pointers)
    elif isinstance(value, str) and PRIVATE.search(value):
        raise ValueError("Private text in projection")


def check_literals(body, *reads):
    for rd in reads:
        for word in filter(None, rd.literals):
            escaped = json.dumps(word.decode(errors="replace"), ensure_ascii=False)[1:-1].encode()
            if word in body or escaped in body:
                raise Fault(403)
