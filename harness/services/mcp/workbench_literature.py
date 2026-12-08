"""Read-only literature projections for a trusted Workbench Host.

The Host owns one LiteratureBinding per session and supplies live authorization
and registered, read-only adapters. Adapters receive private SourceRead inputs
and echo receipt_fields() alongside the MCP status and side-effect counters.
A catalog adapter returns a pinned snapshot_id, coverage and records for the
query (or the selected fixed record for detail). A library adapter also returns
members and membership_coverage for the independent manifest. Adapter envelopes
and read_receipts are internal. Use public_literature_reply before forwarding.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from queue import Empty, Queue
from secrets import token_hex
from threading import BoundedSemaphore, RLock, Thread
from time import monotonic

from . import Rejection, receipt

FORMAL = "scicrucible-summary/1"
LEGACY = "scicrucible-summary/legacy-counts"
CATALOG = "workbench-literature/1"
EVIDENCE_QUERY = "materials.scicrucible.query"
VIEWS = ("library", "recent", "published", "terms")
RELATED = {"recent": "push", "published": "template"}
KINDS = {
    "library": "paper",
    "recent": "paper",
    "published": "paper",
    "terms": "term",
    "push": "push",
    "template": "template",
}
COUNTERS = ("project_write_count", "external_write_count", "external_submit_count")
HEX = re.compile(r"[0-9a-f]{64}")
KEY = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,255}")
REF = re.compile(r"[a-z][a-z0-9_.-]+:[A-Za-z0-9_][A-Za-z0-9_./:#-]{0,1023}")
MAX_PAGE = 25
MAX_BYTES = 120_000
MAX_TEXT = 16 * 1024
TOKEN_TTL = 600
MAX_TOKENS = 4096
DENIED = {"status": "denied", "code": "ACCESS_DENIED"}
INVALID = {"status": "error", "code": "INVALID_PARAMETER"}


class _ProtocolError(ValueError):
    pass


def _integer(value, minimum=1):
    return type(value) is int and minimum <= value < 2**53


def _matches(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _logical_ref(value):
    return (
        _matches(REF, value)
        and ".." not in value.split("/")
        and "//" not in value
        and not value.startswith("file:")
    )


def _utf8(value):
    if not isinstance(value, str):
        raise _ProtocolError
    return value.encode("utf-8", errors="strict")


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _status(status, code):
    return {"status": status, "code": code}


@dataclass(frozen=True)
class LiteratureSource:
    source_id: str
    version: int
    read: Callable[[SourceRead], dict]
    contract: str = CATALOG
    author_id: str | None = None
    dataset: str | None = None


@dataclass(frozen=True)
class LiteratureGrant:
    """Arguments to the Host's live authorization check, including resource version."""

    project_id: str
    ownership_version: int
    generation: str
    slot: str
    source_id: str
    source_version: int
    right: str
    author_id: str | None = None
    dataset: str | None = None
    record_id: str | None = None
    record_version: int | None = None


@dataclass(frozen=True)
class SourceRead:
    scope: LiteratureGrant
    request_id: str
    source_generation: str
    contract: str
    query: str
    deadline: float
    rights: tuple[str, ...]
    expected_snapshot: str | None = None

    @property
    def project_id(self):
        return self.scope.project_id

    @property
    def ownership_version(self):
        return self.scope.ownership_version

    @property
    def record_id(self):
        return self.scope.record_id

    def receipt_fields(self):
        scope = self.scope
        evidence = scope.slot == "evidence"
        return {
            "request_id": self.request_id,
            "capability_id": EVIDENCE_QUERY if evidence else "materials.literature.read",
            "scope": {
                "project_id": scope.project_id,
                "ownership_version": scope.ownership_version,
                "generation": scope.generation,
                "source_generation": self.source_generation,
                "slot": scope.slot,
                "source_id": scope.source_id,
                "version": scope.source_version,
                "author_id": scope.author_id,
                "dataset": scope.dataset,
                "record_id": scope.record_id,
                "record_version": scope.record_version,
                "query_sha256": sha256(self.query.encode()).hexdigest(),
                "expected_snapshot": self.expected_snapshot,
                "rights": list(self.rights),
                "contract": self.contract,
            },
        }


@dataclass(frozen=True)
class _Token:
    slot: str
    query: str
    snapshot: str
    source_snapshot: str
    expires: float
    record_id: str | None = None
    version: int | None = None
    offset: int = 0


@dataclass
class _Registration:
    source: LiteratureSource
    generation: str = field(default_factory=lambda: token_hex(32))
    legacy_enabled: bool = False


@dataclass(frozen=True)
class _BindingState:
    project: str
    version: int
    generation: str
    registrations: dict[str, _Registration]


@dataclass
class _Prepared:
    body: dict
    receipt: dict | None = None
    grants: tuple[LiteratureGrant, ...] = ()
    source_snapshot: str | None = None


class LiteratureBinding:
    """Session-local handles and read generations. Rebind even for the same project."""

    def __init__(
        self,
        project_id: str,
        ownership_version: int,
        sources: Mapping[str, LiteratureSource],
        authorize: Callable[[LiteratureGrant], bool],
        *,
        timeout: float = 10,
    ):
        if not 0 < timeout <= 10:
            raise ValueError("Literature timeout must be within (0, 10] seconds")
        self._lock = RLock()
        self._authorize = authorize
        self._timeout = timeout
        self._tokens: dict[str, _Token] = {}
        # Bound provider calls even if an adapter ignores its deadline.
        self._provider_slots = BoundedSemaphore(16)
        self.rebind(project_id, ownership_version, sources)

    def rebind(self, project_id, ownership_version, sources):
        if not _matches(KEY, project_id) or not _integer(ownership_version):
            raise ValueError("Invalid project binding")
        registrations = {}
        for slot, source in sources.items():
            if (
                slot not in (*KINDS, "evidence")
                or not isinstance(source, LiteratureSource)
                or not _matches(KEY, source.source_id)
                or not _integer(source.version)
                or not callable(source.read)
                or (slot in ("published", "template") and not _matches(KEY, source.author_id))
                or (slot == "evidence" and not _logical_ref("dataset:" + (source.dataset or "")))
            ):
                raise ValueError("Invalid literature source registration")
            registrations[slot] = _Registration(source)
        with self._lock:
            self._state = _BindingState(project_id, ownership_version, token_hex(32), registrations)
            self._tokens.clear()

    def set_legacy_summary(self, slot, enabled):
        if slot != "evidence" or type(enabled) is not bool:
            raise ValueError("Expected an evidence registration and a boolean")
        with self._lock:
            current = self._state.registrations[slot]
            if current.legacy_enabled != enabled:
                self._state.registrations[slot] = _Registration(
                    current.source, legacy_enabled=enabled
                )
                self._purge(slot)

    def _purge(self, slot):
        for key in [key for key, token in self._tokens.items() if token.slot == slot]:
            del self._tokens[key]

    def _lookup(self, key):
        token = self._tokens.get(key)
        if token and token.expires <= monotonic():
            del self._tokens[key]
            return None
        return token

    def _save(self, tokens):
        now = monotonic()
        for key in [key for key, token in self._tokens.items() if token.expires <= now]:
            del self._tokens[key]
        while len(self._tokens) + len(tokens) > MAX_TOKENS:
            del self._tokens[next(iter(self._tokens))]
        self._tokens.update(tokens)

    def _allowed(self, grant):
        try:
            return self._authorize(grant) is True
        except Exception:
            return False


def _grant(state, slot, source, right, record=None):
    return LiteratureGrant(
        state.project,
        state.version,
        state.generation,
        slot,
        source.source_id,
        source.version,
        right,
        source.author_id,
        source.dataset,
        record.record_id if record else None,
        record.version if record else None,
    )


def _receipt(request, raw):
    expected = request.receipt_fields()
    scope = raw.get("scope") if isinstance(raw, dict) else None
    if (
        not isinstance(raw, dict)
        or type(raw.get("schema_version")) is not int
        or raw["schema_version"] != 1
        or raw.get("request_id") != expected["request_id"]
        or raw.get("capability_id") != expected["capability_id"]
        or not isinstance(scope, dict)
        or scope.keys() != expected["scope"].keys()
        # Compare JSON to distinguish bool, float and int in the echoed scope.
        or any(_json(scope[key]) != _json(value) for key, value in expected["scope"].items())
        or any(type(raw.get(key)) is not int or raw[key] != 0 for key in COUNTERS)
    ):
        raise _ProtocolError
    return expected | {"status": raw.get("status"), **{key: 0 for key in COUNTERS}}


def _evidence(request, raw, internal):
    result = raw["result"]
    if not isinstance(result, dict) or result.get("native_call_status") != "called":
        raise _ProtocolError
    summary = result.get("summary")
    native = raw.get("native_receipt_ref")
    if not isinstance(summary, dict) or not _matches(
        re.compile(r"mcp:scicrucible/native/[0-9a-f]{64}"), native
    ):
        raise _ProtocolError
    legacy = request.contract == LEGACY
    operation = summary.get("status" if legacy else "operation_status")
    matched, returned = summary.get("matched_records"), summary.get("returned_records")
    if (
        operation not in ("ok", "no_match")
        or not _integer(matched, 0)
        or not _integer(returned, 0)
        or returned > matched
        or (operation == "no_match" and matched)
    ):
        raise _ProtocolError
    card = {
        "status": "empty" if operation == "no_match" else "ready",
        "matched_records": matched,
        "returned_records": returned,
    }
    if legacy:
        if (
            set(summary) != {"status", "matched_records", "returned_records"}
            or result.get("receipt_ref") != native
        ):
            raise _ProtocolError
        internal.update(native_receipt_ref=native, receipt_ref=result["receipt_ref"])
        return card | {"label": "旧版摘要 · 仅计数"}

    derived = raw.get("derived_summary_ref")
    if summary.get("receipt_ref") != native or not _matches(
        re.compile(r"mcp:scicrucible/summary/[0-9a-f]{64}"), derived
    ):
        raise _ProtocolError
    refs = result.get("record_refs", [])
    pattern = re.compile(re.escape(native) + r"#/payload/records/(0|[1-9][0-9]{0,7})")
    if (
        not isinstance(refs, list)
        or len(refs) > returned
        or any(not _matches(pattern, ref) or int(ref.rsplit("/", 1)[1]) >= returned for ref in refs)
        or len(refs) != len(set(refs))
    ):
        raise _ProtocolError
    internal.update(
        dataset=request.scope.dataset,
        native_receipt_ref=native,
        derived_summary_ref=derived,
        receipt_ref=summary["receipt_ref"],
    )
    card.update(
        dataset=request.scope.dataset,
        native_call_status="called",
        operation_status=operation,
        native_receipt_ref=native,
        derived_summary_ref=derived,
        resource_ref=derived,
    )
    if refs:
        card["record_refs"] = refs[:24]
    return card


def _coverage(cov):
    if not isinstance(cov, dict) or type(cov.get("complete")) is not bool:
        raise _ProtocolError
    skipped = cov.get("skipped")
    if (
        not isinstance(skipped, list)
        or len(skipped) > 64
        or any(not _matches(KEY, s) for s in skipped)
    ):
        raise _ProtocolError
    if cov["complete"] == bool(skipped):
        raise _ProtocolError
    return {"complete": cov["complete"], "skipped": list(dict.fromkeys(skipped))}


def _skip(coverage, reason):
    coverage["complete"] = False
    if reason not in coverage["skipped"]:
        coverage["skipped"].append(reason)


def _key(row):
    if (
        isinstance(row, dict)
        and _matches(KEY, row.get("record_id"))
        and _integer(row.get("version"))
    ):
        return row["record_id"], row["version"]
    raise _ProtocolError


def _records(raw, request, slot):
    if not isinstance(raw, list):
        raise _ProtocolError
    records = {}
    kind = KINDS[slot]
    for row in raw:
        if (
            not isinstance(row, dict)
            or row.get("project_id") != request.project_id
            or not _integer(row.get("ownership_version"))
            or row["ownership_version"] != request.ownership_version
        ):
            raise _ProtocolError
        if kind == "paper" and row.get("kind") == "fragment":
            continue
        if row.get("kind") != kind:
            raise _ProtocolError
        key = _key(row)
        if slot in ("published", "template") and row.get("author_id") != request.scope.author_id:
            continue
        if key in records:
            raise _ProtocolError
        records[key] = row
    return records


def _members(raw):
    if not isinstance(raw, list):
        raise _ProtocolError
    members = {}
    member_ids = set()
    for item in raw:
        key = _key(item)
        if (
            set(item) != {"record_id", "version", "id", "revision"}
            or not _matches(KEY, item["id"])
            or not _integer(item["revision"])
            or item["id"] in member_ids
            or key in members
        ):
            raise _ProtocolError
        member_ids.add(item["id"])
        members[key] = {"id": item["id"], "revision": item["revision"]}
    return members


def _date_key(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}(-[0-9]{2}){0,2}", value):
        raise _ProtocolError
    date.fromisoformat((value + "-01-01")[:10])
    return int(value.replace("-", "").ljust(8, "0"))


def _project_record(row, slot):
    key, version = _key(row)
    kind = KINDS[slot]
    if not _logical_ref(row.get("source_ref")):
        raise _ProtocolError
    public = {"record_id": key, "version": version, "kind": kind, "source_ref": row["source_ref"]}
    scalar = {
        "paper": ("title", "doi", "direction", "publication_date", "date_precision", "date_type"),
        "term": ("term_zh", "term_en", "definition", "discipline", "edition"),
        "push": ("title", "batch_id", "delivered_at"),
        "template": ("title",),
    }[kind]
    sequences = {
        "paper": ("authors", "keywords"),
        "term": ("aliases",),
        "push": (),
        "template": ("sections",),
    }[kind]
    for key in scalar:
        if key in row:
            _utf8(row[key])
            public[key] = row[key]
    for key in sequences:
        if key in row:
            values = row[key]
            if not isinstance(values, list):
                raise _ProtocolError
            for value in values:
                _utf8(value)
            public[key] = list(values)
    if kind == "paper":
        if "publication_date" in public:
            value = public["publication_date"]
            _date_key(value)
            precision = {4: "year", 7: "month", 10: "day"}[len(value)]
            if public.get("date_precision") != precision or not public.get("date_type"):
                raise _ProtocolError
        elif {"date_precision", "date_type"} & public.keys():
            raise _ProtocolError
    if kind == "push":
        delivered = public.get("delivered_at")
        if (
            not _matches(KEY, public.get("batch_id"))
            or not _date_key(delivered)
            or len(delivered) != 10
        ):
            raise _ProtocolError
    if kind == "term" and not (public.get("term_zh") or public.get("term_en")):
        raise _ProtocolError
    return public


def _normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def _search_match(row, query, slot):
    if not query:
        return True
    if slot == "terms":
        fields = [row.get("term_zh", ""), row.get("term_en", ""), *row.get("aliases", ())]
    else:
        fields = [row.get("title", ""), row.get("direction", ""), *row.get("keywords", ())]
    return any(query in _normalize(value) for value in fields)


def _detail(row, projection, rights):
    locations = []
    if "locator" in rights:
        raw = row.get("locations", [])
        if not isinstance(raw, list) or len(raw) > 128:
            raise _ProtocolError
        for locator in raw:
            if not isinstance(locator, dict):
                raise _ProtocolError
            known = {k: locator[k] for k in ("page", "paragraph", "table") if k in locator}
            if not known or any(not _integer(value) for value in known.values()):
                raise _ProtocolError
            locations.append(known)
    text, truncated = None, False
    if "text" in rights and row.get("text") is not None:
        body = _utf8(row["text"])
        text = body[:MAX_TEXT].decode("utf-8", errors="ignore")
        truncated = len(body) > MAX_TEXT
    return {
        "status": "ready",
        "record": projection,
        "level": "excerpt" if text is not None else "locator" if locations else "catalog",
        "locations": locations,
        "text": text,
        "truncated": truncated,
    }


def _catalog(binding, state, request, source, result, token, grants):
    if not isinstance(result, dict) or not _matches(HEX, result.get("snapshot_id")):
        raise _ProtocolError
    snapshot = result["snapshot_id"]
    if token and token.source_snapshot != snapshot:
        raise Rejection("ACCESS_DENIED", "literature:snapshot")
    slot = request.scope.slot
    reading_catalog = "catalog" in request.rights
    coverage = (
        _coverage(result.get("coverage"))
        if reading_catalog
        else {
            "complete": True,
            "skipped": [],
        }
    )
    members = _members(result.get("members")) if slot == "library" else {}
    membership_coverage = (
        _coverage(result.get("membership_coverage")) if slot == "library" else None
    )
    records = _records(result.get("records"), request, slot) if reading_catalog else {}
    if token and token.record_id:
        key = token.record_id, token.version
        if key not in records or (slot == "library" and key not in members):
            raise Rejection("ACCESS_DENIED", "literature:record")
        row = _project_record(records[key], slot)
        if slot == "library":
            row["membership"] = members[key]
        return _detail(records[key], row, request.rights), snapshot

    rows = []
    query = _normalize(request.query)
    for key in members if slot == "library" else records:
        raw = records.get(key)
        record = _Token(slot, request.query, "", snapshot, 0, *key)
        grant = _grant(state, slot, source, "catalog", record)
        if raw is not None and binding._allowed(grant):
            row = _project_record(raw, slot)
            grants.append(grant)
        elif slot == "library":
            if raw is None and reading_catalog:
                _skip(coverage, "catalog")
            row = {"record_id": key[0], "version": key[1], "kind": "paper"}
        else:
            _skip(coverage, "catalog")
            continue
        if slot == "library":
            row["membership"] = members[key]
        if _search_match(row, query, slot):
            rows.append(row)
    rows.sort(
        key=lambda row: (
            -_date_key(row["publication_date"])
            if slot == "recent" and "publication_date" in row
            else 0,
            row["record_id"],
            row["version"],
        )
    )
    page = {"rows": rows, "coverage": coverage}
    if membership_coverage is not None:
        for reason in membership_coverage["skipped"]:
            _skip(coverage, reason)
        page["membership_coverage"] = membership_coverage
    return page, snapshot


def _run_source(binding, state, slot, registration, query, token, deadline):
    if registration is None:
        return _Prepared(_status("unbound", "SOURCE_UNBOUND"))
    source = registration.source
    detail = token is not None and token.record_id is not None
    right = "evidence" if slot == "evidence" else "members" if slot == "library" else "catalog"
    primary = _grant(state, slot, source, right, token if detail and slot != "library" else None)
    if not binding._allowed(primary):
        return _Prepared(dict(DENIED))
    grants = [primary]
    if detail and slot == "library":
        specific = _grant(state, slot, source, "catalog", token)
        if not binding._allowed(specific):
            return _Prepared(dict(DENIED))
        grants.append(specific)

    optional = ("locator", "text") if detail else ("catalog",) if slot == "library" else ()
    for extra in optional:
        grant = _grant(state, slot, source, extra, token if detail else None)
        if binding._allowed(grant):
            grants.append(grant)
    expected_contracts = (FORMAL, LEGACY) if slot == "evidence" else (CATALOG,)
    if source.contract not in expected_contracts:
        return _Prepared(_status("error", "SOURCE_PROTOCOL_ERROR"), grants=tuple(grants))
    if source.contract == LEGACY and not registration.legacy_enabled:
        return _Prepared(_status("unavailable", "LEGACY_ADAPTER_DISABLED"), grants=tuple(grants))

    request = SourceRead(
        _grant(state, slot, source, right, token if detail else None),
        token_hex(32),
        registration.generation,
        source.contract,
        query,
        deadline,
        tuple(grant.right for grant in grants),
        token.source_snapshot if token else None,
    )
    with binding._lock:
        if binding._state is not state or state.registrations.get(slot) is not registration:
            return _Prepared(dict(DENIED))
    if monotonic() >= deadline:
        return _Prepared(_status("timeout", "DEADLINE_EXCEEDED"), grants=tuple(grants))
    try:
        raw = source.read(request)
        internal = _receipt(request, raw)
        status = raw["status"]
        if (
            status == "rejected"
            and isinstance(raw.get("error"), dict)
            and raw["error"].get("code")
            in (
                "ACCESS_DENIED",
                "BINDING_VERSION_MISMATCH",
                "CREDENTIAL_UNBOUND",
            )
        ):
            return _Prepared(dict(DENIED))
        if status in ("unavailable", "failed", "rejected", "unknown"):
            problem = raw.get("error")
            if isinstance(problem, dict) and problem.get("code") == "DEADLINE_EXCEEDED":
                return _Prepared(_status("timeout", "DEADLINE_EXCEEDED"), grants=tuple(grants))
            return _Prepared(_status("error", "SOURCE_UNAVAILABLE"), grants=tuple(grants))
        if status != "succeeded" or "result" not in raw:
            raise _ProtocolError
        if slot == "evidence":
            return _Prepared(_evidence(request, raw, internal), internal, tuple(grants))
        body, snapshot = _catalog(binding, state, request, source, raw["result"], token, grants)
        return _Prepared(body, internal, tuple(grants), snapshot)
    except Rejection as exc:
        if exc.error["code"] in ("ACCESS_DENIED", "BINDING_VERSION_MISMATCH", "CREDENTIAL_UNBOUND"):
            return _Prepared(dict(DENIED))
        if exc.error["code"] == "DEADLINE_EXCEEDED":
            return _Prepared(_status("timeout", "DEADLINE_EXCEEDED"), grants=tuple(grants))
        return _Prepared(_status("error", "SOURCE_UNAVAILABLE"), grants=tuple(grants))
    except (ValueError, KeyError, TypeError, OverflowError):
        return _Prepared(_status("error", "SOURCE_PROTOCOL_ERROR"), grants=tuple(grants))
    except TimeoutError:
        return _Prepared(_status("timeout", "DEADLINE_EXCEEDED"), grants=tuple(grants))
    except Exception:
        return _Prepared(_status("error", "SOURCE_UNAVAILABLE"), grants=tuple(grants))


def _collect(binding, state, registrations, query, token):
    # Allow the caller time to validate, project and serialize its final envelope.
    deadline = monotonic() + binding._timeout * 0.9
    results = {}
    pending = set()
    queue = Queue()

    def read(slot, registration):
        try:
            result = _run_source(binding, state, slot, registration, query, token, deadline)
            queue.put((slot, result, monotonic()))
        finally:
            binding._provider_slots.release()

    for slot, registration in registrations.items():
        if registration is None:
            results[slot] = _Prepared(_status("unbound", "SOURCE_UNBOUND"))
        elif binding._provider_slots.acquire(blocking=False):
            try:
                Thread(target=read, args=(slot, registration), daemon=True).start()
                pending.add(slot)
            except RuntimeError:
                binding._provider_slots.release()
                results[slot] = _Prepared(_status("error", "SOURCE_UNAVAILABLE"))
        else:
            results[slot] = _Prepared(_status("timeout", "DEADLINE_EXCEEDED"))

    while pending:
        try:
            slot, result, completed = queue.get(timeout=max(0, deadline - monotonic()))
        except Empty:
            break
        pending.remove(slot)
        if completed <= deadline:
            results[slot] = result
        else:
            results[slot] = _Prepared(_status("timeout", "DEADLINE_EXCEEDED"))
    for slot in pending:
        results[slot] = _Prepared(_status("timeout", "DEADLINE_EXCEEDED"))
    return results


def _accept(binding, state, slot, registration, result, token=None):
    if state.registrations.get(slot) is not registration:
        return _Prepared(dict(DENIED))
    if registration is not None:
        source = registration.source
        right = "evidence" if slot == "evidence" else "members" if slot == "library" else "catalog"
        detail = token and token.record_id is not None and slot != "library"
        baseline = _grant(state, slot, source, right, token if detail else None)
        if any(not binding._allowed(grant) for grant in (result.grants or (baseline,))):
            result = _Prepared(dict(DENIED))
        if result.body.get("status") in ("denied", "timeout", "error", "unavailable"):
            binding._purge(slot)
    return result


def _envelope(state, view):
    return {
        "status": "ok",
        "schema_version": 1,
        "view": view,
        "project_id": state.project,
        "ownership_version": state.version,
    }


def _snapshot(state, slot, registration, query, prepared):
    stable = [
        state.generation,
        registration.generation,
        slot,
        query,
        prepared.source_snapshot,
        prepared.body,
    ]
    return sha256(_json(stable)).hexdigest()


def _make_page(state, slot, registration, query, prepared, cursor, limit):
    related = slot in RELATED.values()
    row_key = "items" if related else "rows"
    output = {} if related else {"view": slot}
    if prepared.receipt is None:
        return output | prepared.body, [], None
    snapshot = _snapshot(state, slot, registration, query, prepared)
    if cursor and cursor.snapshot != snapshot:
        raise Rejection("ACCESS_DENIED", "literature:cursor")
    rows = prepared.body["rows"]
    offset = cursor.offset if cursor else 0
    if cursor and not 0 < offset < len(rows):
        raise Rejection("ACCESS_DENIED", "literature:cursor")
    coverage = prepared.body["coverage"]
    selected = rows[offset : offset + limit]
    output.update(
        source_id=registration.source.source_id,
        snapshot_id=snapshot,
        status="partial" if not coverage["complete"] else "ready" if selected else "empty",
        coverage=coverage,
        **{row_key: []},
    )
    if related:
        output["version"] = registration.source.version
        if len(rows) > len(selected):
            _skip(coverage, "row_limit")
            output["status"] = "partial"
    else:
        output["next_cursor"] = None
    if slot == "library":
        membership_coverage = prepared.body["membership_coverage"]
        output["membership_coverage"] = membership_coverage
        if not query and not cursor and membership_coverage["complete"]:
            output["member_count"] = len(rows)
    return output, selected, (snapshot, offset, len(rows))


def _reserve_page(output):
    # Reserve the longer cursor and coverage forms in every source before admitting rows.
    original = output["status"], output["coverage"]
    output["status"] = "partial"
    output["coverage"] = {"complete": False, "skipped": list(original[1]["skipped"])}
    _skip(output["coverage"], "byte_limit")
    if "next_cursor" in output:
        output["next_cursor"] = token_hex(32)
    return original


def _fill_page(answer, output, rows, metadata, prepared, slot, query, tokens, original):
    snapshot, offset, total = metadata
    related = slot in RELATED.values()
    key = "items" if related else "rows"
    expires = monotonic() + TOKEN_TTL
    kept = output[key]
    for row in rows:
        handle = token_hex(32) if "source_ref" in row else None
        kept.append(row | ({"handle": handle} if handle else {}))
        if len(_json(answer)) > MAX_BYTES:
            kept.pop()
            break
        if handle:
            tokens[handle] = _Token(
                slot,
                query,
                snapshot,
                prepared.source_snapshot,
                expires,
                row["record_id"],
                row["version"],
            )
    if len(kept) == len(rows):
        output["status"], output["coverage"] = original
    if not related:
        next_offset = offset + len(kept)
        if not kept or next_offset >= total:
            output["next_cursor"] = None
        else:
            tokens[output["next_cursor"]] = _Token(
                slot,
                query,
                snapshot,
                prepared.source_snapshot,
                expires,
                offset=next_offset,
            )


def _valid_query(query):
    if not isinstance(query, str) or len(query) > 256:
        return False
    return not any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF or c == "\x7f" for c in query)


def read_literature_page(binding, view, query="", cursor=None, limit=MAX_PAGE):
    """Read a page and any first-page supplementary source under one deadline."""
    if view not in VIEWS or not _valid_query(query) or not _integer(limit) or limit > MAX_PAGE:
        return dict(INVALID)
    if cursor is not None and not _matches(HEX, cursor):
        return dict(DENIED)
    with binding._lock:
        state = binding._state
        token = binding._lookup(cursor) if cursor else None
        if cursor and (
            token is None
            or token.record_id is not None
            or token.slot != view
            or token.query != query
        ):
            return dict(DENIED)
        slots = (view, RELATED[view]) if view in RELATED and not cursor else (view,)
        registrations = {slot: state.registrations.get(slot) for slot in slots}

    results = _collect(binding, state, registrations, query, token)
    with binding._lock:
        if binding._state is not state or (cursor and binding._lookup(cursor) is not token):
            return dict(DENIED)
        prepared = {
            slot: _accept(binding, state, slot, registration, results[slot], token)
            for slot, registration in registrations.items()
        }
        if prepared[view].body.get("status") == "denied" and not any(
            value.receipt is not None for slot, value in prepared.items() if slot != view
        ):
            return dict(DENIED)
        answer = _envelope(state, "literature.list") | {"related": {}}
        receipts = {slot: value.receipt for slot, value in prepared.items() if value.receipt}
        if receipts:
            answer["read_receipts"] = receipts
        pages = {}
        try:
            for slot, value in prepared.items():
                pages[slot] = _make_page(
                    state, slot, registrations[slot], query, value, token, limit
                )
                output, _, _ = pages[slot]
                if slot == view:
                    answer["page"] = output
                else:
                    answer["related"][slot] = output
        except Rejection:
            binding._purge(view)
            return dict(DENIED)
        tokens = {}
        reservations = {
            slot: _reserve_page(output)
            for slot, (output, _, metadata) in pages.items()
            if metadata is not None
        }
        for slot, (output, rows, metadata) in pages.items():
            if metadata is not None:
                _fill_page(
                    answer,
                    output,
                    rows,
                    metadata,
                    prepared[slot],
                    slot,
                    query,
                    tokens,
                    reservations[slot],
                )
        if cursor and prepared[view].receipt is not None:
            del binding._tokens[cursor]
        binding._save(tokens)
        return answer


def read_literature_detail(binding, record_handle, snapshot_id):
    if not _matches(HEX, record_handle) or not _matches(HEX, snapshot_id):
        return dict(DENIED)
    with binding._lock:
        state = binding._state
        token = binding._lookup(record_handle)
        if token is None or token.record_id is None or token.snapshot != snapshot_id:
            return dict(DENIED)
        slot = token.slot
        registration = state.registrations[slot]

    result = _collect(binding, state, {slot: registration}, token.query, token)[slot]
    with binding._lock:
        if binding._state is not state or binding._lookup(record_handle) is not token:
            return dict(DENIED)
        result = _accept(binding, state, slot, registration, result, token)
        if result.body.get("status") == "denied":
            return dict(DENIED)
        answer = _envelope(state, "literature.detail") | {"detail": result.body}
        if result.receipt is None:
            return answer
        answer.update(
            handle=record_handle, snapshot_id=snapshot_id, read_receipts={slot: result.receipt}
        )
        if len(_json(answer)) > MAX_BYTES:
            answer["detail"] = _status("error", "SOURCE_BYTE_LIMIT")
            del answer["read_receipts"]
        return answer


def read_literature_evidence(binding):
    """Project the independent evidence card without issuing any literature tokens."""
    slot = "evidence"
    with binding._lock:
        state = binding._state
        registration = state.registrations.get(slot)
    result = _collect(binding, state, {slot: registration}, "", None)[slot]
    with binding._lock:
        if binding._state is not state:
            return dict(DENIED)
        result = _accept(binding, state, slot, registration, result)
        if result.body.get("status") == "denied":
            return dict(DENIED)
        answer = _envelope(state, "literature.evidence") | {"summary": {"evidence": result.body}}
        if result.receipt:
            answer["read_receipts"] = {slot: result.receipt}
        return answer


def scicrucible_summary_source(layout, project_id, ownership_version, config, *, read_entry):
    """Adapt the registered dataset through the existing formal, summary-only MCP reader."""
    from .workbench_read import open_workbench_read

    evidence = config.get("evidence")
    if evidence is None:
        return None
    # Only a trusted registration and credential reader may construct this adapter.
    if not callable(read_entry):
        raise ValueError("A Host credential reader is required")
    registration = {"evidence": dict(evidence)}
    dataset_id = Path(evidence["dataset"]).as_posix()
    root = Path(evidence["root"]).resolve()

    def read(request):
        if (request.project_id, request.ownership_version, request.scope.dataset) != (
            project_id,
            ownership_version,
            dataset_id,
        ):
            raise Rejection("ACCESS_DENIED", "literature:evidence-binding")
        server, _, dataset = open_workbench_read(
            layout,
            project_id,
            ownership_version,
            registration,
            read_entry=read_entry,
        )
        fields = request.receipt_fields()
        if dataset is None:
            return receipt(fields, status="unavailable") | {"scope": fields["scope"]}
        if dataset != root / dataset_id:
            raise Rejection("ACCESS_DENIED", "literature:evidence-dataset")
        remaining = request.deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError
        envelope = {
            "schema_version": 1,
            "request_id": request.request_id,
            "capability_id": EVIDENCE_QUERY,
            "deadline_at": (datetime.now(UTC) + timedelta(seconds=remaining)).isoformat(),
            "identity": {
                "schema_version": 1,
                "workspace_id": "llm-materials",
                "project_id": project_id,
                "expected_binding_version": ownership_version,
            },
            "input": {
                "native_request": {
                    "schema_version": "llm-mc-scicrucible-request/1.0",
                    "project_id": project_id,
                    "action": "query",
                    "payload": {"dataset": str(dataset), "summary_only": True},
                },
            },
        }
        raw = server.call(EVIDENCE_QUERY, envelope)
        return raw | {"scope": fields["scope"]}

    return LiteratureSource("scicrucible", 1, read, contract=FORMAL, dataset=dataset_id)


def public_literature_reply(answer):
    """Strip the verified internal receipts before sending or caching public JSON."""
    return {key: value for key, value in answer.items() if key != "read_receipts"}


def dispatch_literature_read(binding, command):
    """Validate the exact parsed parameters forwarded by the trusted Host."""
    if not isinstance(command, dict):
        return dict(INVALID)
    view = command.get("view")
    if view == "literature.list" and set(command) == {"view", "scope", "query", "cursor"}:
        encoded, cursor = command["query"], command["cursor"]
        if cursor != "-" and not _matches(HEX, cursor):
            return dict(INVALID)
        if encoded == "-":
            query = ""
        elif _matches(re.compile(r"[A-Za-z0-9_-]{1,1366}"), encoded):
            try:
                data = base64.b64decode(
                    encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True
                )
                query = data.decode("utf-8")
            except (binascii.Error, UnicodeDecodeError):
                return dict(INVALID)
            if base64.urlsafe_b64encode(data).decode().rstrip("=") != encoded:
                return dict(INVALID)
        else:
            return dict(INVALID)
        return read_literature_page(
            binding, command["scope"], query, None if cursor == "-" else cursor
        )
    if (
        view == "literature.detail"
        and set(command) == {"view", "handle", "snapshot_id"}
        and _matches(HEX, command["handle"])
        and _matches(HEX, command["snapshot_id"])
    ):
        return read_literature_detail(binding, command["handle"], command["snapshot_id"])
    return dict(INVALID)
