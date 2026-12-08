
"""Fixed-version, read-only material sources for the private Workbench Host channel.

The Host owns registry, grants, and audit. Only the command string is client input.
The worker entry point re-resolves the sealed context against those dependencies.
"""

from __future__ import annotations

import base64
import bisect
import copy
import csv
import hmac
import io
import json
import logging
import math
import os
import re
import stat
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cached_property
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

READ_ACTIONS = frozenset({"sources", "describe", "query", "get", "aggregate"})
DATA_ACTIONS = READ_ACTIONS - {"sources"}
KINDS = ("experiment", "theory")
PUBLIC_SOURCES = {"local": "UHTC", "team": "团队共享库", "mp": "Materials Project"}
MAX_COMMAND = 4096
MAX_REPLY = 64 * 1024
MAX_SNAPSHOT = 20 * 1024 * 1024
SAFE_INTEGER = 2**53 - 1
SELECTOR = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*(?:\.[A-Za-z0-9_-]+)*")
DIGEST = re.compile(r"[0-9a-f]{64}")
B64URL = re.compile(r"[A-Za-z0-9_-]+")
SELECTOR_KEYS = {"sourceId", "snapshotId", "digest"}
EXTRA_FIELDS = frozenset({"@conditions", "@evidenceRefs", "@rawText"})


class MaterialError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _error(code):
    if code == "ACCESS_DENIED":
        status = "denied"
    elif code == "INVALID_PARAMETER":
        status = "rejected"
    else:
        status = "unavailable"
    return {"status": status, "code": code}


def _json(value, *, sort_keys=False):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
                      sort_keys=sort_keys).encode("utf-8")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _bad_constant(_):
    raise ValueError("non-JSON number")


class _SourceInt(int):
    def __new__(cls, literal):
        number = super().__new__(cls, literal)
        number.literal = str(literal)
        return number


class _SourceFloat(float):
    def __new__(cls, literal):
        number = super().__new__(cls, literal)
        number.literal = str(literal)
        return number


def _load(raw, *, source_numbers=False):
    return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_bad_constant,
                      parse_float=_SourceFloat if source_numbers else float,
                      parse_int=_SourceInt if source_numbers else int)


def _sha(body):
    return sha256(body).hexdigest()


def _identifier(value):
    return isinstance(value, str) and len(value) <= 128 and SELECTOR.fullmatch(value) is not None


def _digest(value):
    return isinstance(value, str) and DIGEST.fullmatch(value) is not None


def _int(value, lo, hi):
    return type(value) is int and lo <= value <= hi


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _check(condition, code="INVALID_PARAMETER"):
    if not condition:
        raise MaterialError(code)


@dataclass(frozen=True)
class Field:
    id: str
    label: str
    type: str = "number"
    role: str = "property"
    unit: str | None = None
    basis: str | None = None
    nullable: bool = True
    enum: tuple[str, ...] = ()
    property_key: str | None = None

    def public(self):
        return {"id": self.id, "label": self.label, "type": self.type, "role": self.role,
                "unit": self.unit, "basis": self.basis, "nullable": self.nullable, "enum": list(self.enum)}


@dataclass(frozen=True)
class RowCheck:
    id: str
    state: str
    reason: str | None = None
    kind: str | None = None
    kind_evidence: str | None = None
    formula: str | None = None


@dataclass(frozen=True)
class Verification:
    source_id: str
    snapshot_id: str
    digest: str
    mapping_version: str
    rows: tuple[RowCheck, ...]


@dataclass(frozen=True)
class Registration:
    source_id: str
    snapshot_id: str
    owner_project: str
    root: Path
    manifest_digest: str
    digest: str
    mapping_version: str
    fields: tuple[Field, ...]
    verification: Verification | None = None
    read_only: bool = False
    label: str | None = None
    kind: str = "local"
    date: str | None = None
    actions: frozenset[str] = READ_ACTIONS
    detail_fields: frozenset[str] = frozenset()

    def version(self):
        return {"id": self.snapshot_id, "digest": self.digest, "date": self.date,
                "mappingVersion": self.mapping_version}

    def selector(self):
        return {"sourceId": self.source_id, "snapshotId": self.snapshot_id, "digest": self.digest}

    @cached_property
    def fingerprint(self):
        return _normalize_entry(self)


class MaterialRegistry:
    """Deployment registry of explicitly registered local copies."""

    def __init__(self, registrations=()):
        self._entries = {}
        self._mapping_versions = {}
        self._lock = threading.RLock()
        for entry in registrations:
            _check((entry.source_id, entry.snapshot_id) not in self._entries, "CONTENT_CHANGED")
            self.register(entry)

    def register(self, entry):
        """Replace a receipt for the same mapping, or register a fresh selector."""
        ids = [column.id for column in entry.fields]
        _check(isinstance(entry.fields, tuple) and isinstance(entry.actions, frozenset)
               and isinstance(entry.detail_fields, frozenset)
               and (entry.verification is None or isinstance(entry.verification.rows, tuple))
               and _identifier(entry.source_id) and _identifier(entry.snapshot_id)
               and _identifier(entry.mapping_version) and _digest(entry.digest)
               and _digest(entry.manifest_digest) and _text(entry.owner_project)
               and entry.kind in ("local", "team", "mp")
               and len(set(ids)) == len(ids) and all(map(_identifier, ids))
               and all(column.type in ("number", "text", "enum") for column in entry.fields)
               and entry.actions <= READ_ACTIONS and entry.detail_fields <= EXTRA_FIELDS)
        key = entry.source_id, entry.snapshot_id
        with self._lock:
            previous = self._entries.get(key)
            if previous is not None:
                _check(entry == previous or (
                    entry.mapping_version == previous.mapping_version
                    and entry.digest == previous.digest
                    and entry.fields == previous.fields
                    and entry.manifest_digest == previous.manifest_digest
                    and entry.owner_project == previous.owner_project
                ), "CONTENT_CHANGED")
            # A completed mapping may be withdrawn under the same selector. Replacing
            # a completed per-row decision requires a new mapping/selector.
            seen = self._mapping_versions.setdefault(key, {})
            if entry.verification is not None:
                for row in entry.verification.rows:
                    if row.state in ("pass", "reject") and row.id in seen:
                        _check(seen[row.id] == row, "CONTENT_CHANGED")
                seen.update((row.id, row) for row in entry.verification.rows if row.state in ("pass", "reject"))
            self._entries[key] = entry

    def lookup(self, source_id, snapshot_id):
        with self._lock:
            return self._entries.get((source_id, snapshot_id))

    def versions(self):
        with self._lock:
            return tuple(self._entries.values())


@dataclass(frozen=True)
class Grant:
    id: str
    principal: str
    project: str
    owner_project: str
    source_id: str
    snapshot_id: str
    digest: str
    mapping_version: str
    actions: frozenset[str]
    fields: frozenset[str]
    expires_at: float
    revision: int


@dataclass(frozen=True)
class HostBinding:
    handle: str = field(repr=False)
    principal: str
    project: str
    session_id: str
    generation: int
    ownership_version: int


class MaterialGrants:
    """Private deployment authority. Mutations are control-plane operations only.

    Production Host and worker can supply an authority backed by the same private
    grant/session tables and signing key. This implementation holds them in memory.
    """

    def __init__(self, *, now=time.time):
        self.now = now
        self._key = os.urandom(32)
        self._lock = threading.RLock()
        self._bindings = {}
        self._sessions = {}
        self._grants = {}
        self._revisions = {}
        self._scope_revisions = {}
        self._listeners = defaultdict(set)

    def bind(self, principal, project, session_id, generation, ownership_version):
        _check(all(_text(v) for v in (principal, project, session_id))
               and _int(generation, 1, SAFE_INTEGER) and _int(ownership_version, 1, SAFE_INTEGER))
        binding = HostBinding(uuid4().hex, principal, project, session_id, generation, ownership_version)
        with self._lock:
            previous = self._sessions.get(session_id)
            if previous is not None:
                _check(generation > previous.generation and ownership_version > previous.ownership_version,
                       "ACCESS_DENIED")
                self.revoke_binding(previous)
            self._bindings[binding.handle] = binding
            self._sessions[session_id] = binding
        return binding

    def revoke_binding(self, binding):
        with self._lock:
            if self._bindings.get(binding.handle) is binding:
                del self._bindings[binding.handle]
                for listener in self._listeners.pop(binding.handle, ()):
                    listener()

    def current(self, handle):
        with self._lock:
            return self._bindings.get(handle)

    def _invalidate_scope(self, grant):
        scope = grant.principal, grant.project
        self._scope_revisions[scope] = self._scope_revisions.get(scope, 0) + 1
        for binding in self._bindings.values():
            if (binding.principal, binding.project) == scope:
                for listener in self._listeners[binding.handle]:
                    listener()

    def put(self, grant):
        _check(isinstance(grant, Grant) and grant.actions <= READ_ACTIONS and math.isfinite(grant.expires_at)
               and _int(grant.revision, 1, SAFE_INTEGER))
        with self._lock:
            _check(grant.revision > self._revisions.get(grant.id, 0), "ACCESS_DENIED")
            previous = self._grants.get(grant.id)
            self._grants[grant.id] = grant
            self._revisions[grant.id] = grant.revision
            if previous is not None:
                self._invalidate_scope(previous)
            if previous is None or (previous.principal, previous.project) != (grant.principal, grant.project):
                self._invalidate_scope(grant)

    def revoke(self, grant_id):
        with self._lock:
            grant = self._grants.pop(grant_id, None)
            if grant is not None:
                self._invalidate_scope(grant)

    def lookup(self, binding, entry, action):
        with self._lock:
            matches = [grant for grant in self._grants.values()
                       if (grant.principal, grant.project, grant.owner_project, grant.source_id, grant.snapshot_id,
                           grant.digest, grant.mapping_version)
                       == (binding.principal, binding.project, entry.owner_project, entry.source_id,
                           entry.snapshot_id, entry.digest, entry.mapping_version)
                       and grant.expires_at > self.now() and action in grant.actions]
        _check(len(matches) <= 1, "BACKEND_UNAVAILABLE")
        return next(iter(matches), None)

    def scope_revision(self, binding):
        with self._lock:
            return self._scope_revisions.get((binding.principal, binding.project), 0)

    def _sign(self, claims):
        raw = _json(claims, sort_keys=True)
        return raw, hmac.digest(self._key, raw, "sha256")

    def _unseal(self, context):
        _check(type(context) is tuple and len(context) == 2
               and all(type(value) is bytes for value in context), "ACCESS_DENIED")
        raw, signature = context
        _check(len(raw) <= MAX_REPLY and hmac.compare_digest(signature, hmac.digest(self._key, raw, "sha256")),
               "ACCESS_DENIED")
        return _load(raw.decode("utf-8"))


class MaterialAudit:
    def __init__(self, key, sink, *, notify=None, now=time.time):
        if not isinstance(key, bytes) or len(key) < 32:
            raise ValueError("an audit tagging key of at least 32 bytes is required")
        self._key, self._sink, self._notify, self._now = key, sink, notify, now

    def denied(self, stage, request_id, binding, source_id, action):
        def tag(value):
            if value is None:
                return None
            return hmac.digest(self._key, value.encode("utf-8"), "sha256").hex()

        try:
            self._sink({
                "at": self._now(), "requestId": request_id, "stage": stage,
                "principalTag": tag(binding.principal if binding else None), "sourceTag": tag(source_id),
                "generation": binding.generation if binding else None,
                "action": action if action in READ_ACTIONS else "unsupported", "code": "ACCESS_DENIED",
            })
        except Exception:
            if self._notify is not None:
                try:
                    self._notify("material audit delivery failed")
                    return
                except Exception:
                    pass
            logging.getLogger(__name__).error("material audit delivery failed")


def _deny(audit, stage, request_id, binding, source_id, action):
    try:
        audit.denied(stage, request_id, binding, source_id, action)
    except Exception:
        logging.getLogger(__name__).error("material audit delivery failed")


class ReadControl:
    """Cooperative cancellation/deadline for Host and worker reads."""

    def __init__(self, *, cancelled=lambda: False, timeout=None, clock=time.monotonic):
        self.cancelled = cancelled
        self._clock = clock
        self._deadline = None if timeout is None else clock() + timeout

    def check(self):
        _check(not self.cancelled(), "ACCESS_DENIED")
        _check(self._deadline is None or self._clock() < self._deadline, "BACKEND_UNAVAILABLE")



def _selector(payload):
    _check(_identifier(payload.get("sourceId")) and _identifier(payload.get("snapshotId"))
           and _digest(payload.get("digest")))
    return {key: payload[key] for key in SELECTOR_KEYS}


def _filter(value):
    _check(isinstance(value, dict) and value.keys() <= {"text", "kind"})
    text = value.get("text", "")
    _check(isinstance(text, str) and len(text.strip()) <= 128)
    kind = value.get("kind")
    _check("kind" not in value or kind in KINDS)
    return {"text": text.strip(), **({"kind": kind} if kind else {})}


def _query_arguments(filter=None, limit=60, offset=0, sample="none"):
    _check(_int(limit, 1, 200) and _int(offset, 0, SAFE_INTEGER))
    if sample != "none":
        _check(isinstance(sample, dict) and sample.keys() == {"size", "seed"}
               and _int(sample["size"], 1, 5000) and _int(sample["seed"], -SAFE_INTEGER, SAFE_INTEGER))
    return _filter({} if filter is None else filter)


def _validate(action, payload):
    _check(isinstance(payload, dict))
    if action == "sources":
        _check(not payload)
        return {}
    _selector(payload)
    keys = {
        "describe": set(), "query": {"filter", "limit", "offset", "sample"}, "get": {"id"},
        "aggregate": {"filter", "type", "x", "y", "bins", "groupBy"},
    }
    _check(payload.keys() <= SELECTOR_KEYS | keys[action])
    arguments = {key: value for key, value in payload.items() if key not in SELECTOR_KEYS}
    if "filter" in arguments:
        _filter(arguments["filter"])
    if action == "query":
        _query_arguments(**arguments)
    elif action == "get":
        _check(_text(arguments.get("id")) and len(arguments["id"]) <= 1024)
    elif action == "aggregate":
        _check(arguments.get("type") in ("histogram", "trend") and _identifier(arguments.get("x"))
               and _int(arguments.get("bins", 10), 1, 100)
               and arguments.get("groupBy") in (None, "kind"))
        if arguments["type"] == "trend":
            _check(_identifier(arguments.get("y")))
        else:
            _check(arguments.get("y") is None)
    return arguments


def parse_material_command(line):
    _check(isinstance(line, str) and len(line) <= MAX_COMMAND)
    parts = line.split(" ")
    _check(len(parts) >= 2 and parts[0] == "/materials")
    action = parts[1]
    _check(action in READ_ACTIONS, "ACCESS_DENIED")
    if action == "sources":
        _check(len(parts) == 2)
        return action, {}
    _check(len(parts) == 3 and B64URL.fullmatch(parts[2]) is not None)
    token = parts[2].encode("ascii")
    try:
        raw = base64.urlsafe_b64decode(token + b"=" * (-len(token) % 4))
        _check(base64.urlsafe_b64encode(raw).rstrip(b"=") == token)
        payload = _load(raw.decode("utf-8"))
        _json(payload)  # also rejects lone surrogates and numbers that overflow JSON output
    except (ValueError, RecursionError) as error:
        raise MaterialError("INVALID_PARAMETER") from error
    _validate(action, payload)
    return action, payload


def _normalize_entry(entry):
    receipt = entry.verification
    verification = None if receipt is None else [
        receipt.source_id, receipt.snapshot_id, receipt.digest, receipt.mapping_version,
        [vars(row) for row in receipt.rows],
    ]
    return _sha(_json([
        entry.selector(), str(entry.root), entry.owner_project, entry.manifest_digest,
        entry.mapping_version, entry.label, entry.kind, entry.date, entry.read_only,
        sorted(entry.actions), sorted(entry.detail_fields), [vars(column) for column in entry.fields],
        verification,
    ], sort_keys=True))


@dataclass(frozen=True)
class _Access:
    entry: Registration
    grant: Grant

    @property
    def fields(self):
        return self.grant.fields & ({column.id for column in self.entry.fields} | self.entry.detail_fields)

    @property
    def actions(self):
        return self.grant.actions & self.entry.actions

    def proof(self):
        return [self.entry.fingerprint, self.grant.id, self.grant.revision,
                self.grant.expires_at, sorted(self.actions), sorted(self.fields)]


def _access(registry, grants, binding, action, selector):
    if action == "sources":
        visible = []
        for entry in sorted(registry.versions(), key=lambda e: (e.source_id, e.snapshot_id)):
            if "sources" in entry.actions:
                grant = grants.lookup(binding, entry, "sources")
                if grant is not None:
                    visible.append(_Access(entry, grant))
        return tuple(visible)

    source_id, snapshot_id = selector["sourceId"], selector["snapshotId"]
    entry = registry.lookup(source_id, snapshot_id)
    if entry is None:
        if source_id in PUBLIC_SOURCES and not any(e.source_id == source_id for e in registry.versions()):
            raise MaterialError("SOURCE_UNBOUND")
        raise MaterialError("ACCESS_DENIED")
    grant = grants.lookup(binding, entry, action)
    _check(grant is not None and action in entry.actions and entry.read_only is True, "ACCESS_DENIED")
    _check(entry.digest == selector["digest"], "CONTENT_CHANGED")
    return (_Access(entry, grant),)


def _proof(access):
    # The context binds effective permissions without exposing internal proof data.
    return _sha(_json([item.proof() for item in access]))


def _directory(access):
    sources = {
        key: {"id": key, "kind": key, "label": label, "status": "unbound", "reason": "SOURCE_UNBOUND",
              "versions": [], "features": []}
        for key, label in PUBLIC_SOURCES.items()
    }
    for item in access:
        entry = item.entry
        source = sources.setdefault(entry.source_id, {
            "id": entry.source_id, "kind": entry.kind, "label": entry.label or entry.source_id,
            "versions": [], "features": [],
        })
        source.update(status="ready", reason=None)
        if entry.label:
            source["label"] = entry.label
        source["versions"].append(entry.version())
        if entry.read_only:
            source["features"] = sorted(set(source["features"]) | (item.actions & DATA_ACTIONS))
    return {"sources": list(sources.values())}


def _binding_claims(binding):
    return [binding.handle, binding.principal, binding.project, binding.session_id,
            binding.generation, binding.ownership_version]


def _current_binding(claims, grants):
    binding = grants.current(claims["binding"][0])
    _check(binding is not None and _binding_claims(binding) == claims["binding"]
           and grants.now() < claims["expires"] and grants.scope_revision(binding) == claims["scopeRevision"],
           "ACCESS_DENIED")
    return binding


def _current_claims(claims, registry, grants):
    binding = _current_binding(claims, grants)
    try:
        access = _access(registry, grants, binding, claims["action"], claims["selector"])
        _check(_proof(access) == claims["proof"], "CONTENT_CHANGED")
    finally:
        _current_binding(claims, grants)
    return binding, access


def resolve_material_grant(binding, selector, action, *, registry, grants, request_id=None):
    """Host authorization using a trusted binding object. The result stays private."""
    _check(action in READ_ACTIONS and isinstance(binding, HostBinding)
           and grants.current(binding.handle) is binding, "ACCESS_DENIED")
    revision = grants.scope_revision(binding)
    access = _access(registry, grants, binding, action, selector)
    expires = min([grants.now() + 30, *(item.grant.expires_at for item in access)])
    claims = {"binding": _binding_claims(binding), "requestId": request_id or uuid4().hex,
              "action": action, "selector": selector, "expires": expires,
              "scopeRevision": revision, "proof": _proof(access)}
    _current_claims(claims, registry, grants)
    return grants._sign(claims)


def _envelope(data, selector):
    return {"status": "ok", "schema_version": 1,
            **(selector or dict.fromkeys(("sourceId", "snapshotId", "digest"))), "data": data}


def execute_material_command(binding, line, *, registry, grants, audit, control=None):
    """Host-facing entry point. Bind, authorize, invoke, and recheck before return."""
    control = control or ReadControl()
    request_id = uuid4().hex
    action, selector = None, {}
    if isinstance(line, str):
        parts = line.split(" ", 2)
        if len(parts) >= 2:
            action = parts[1]
    try:
        _check(isinstance(binding, HostBinding) and grants.current(binding.handle) is binding, "ACCESS_DENIED")
        action, payload = parse_material_command(line)
        selector = _selector(payload) if action != "sources" else {}
        context = resolve_material_grant(
            binding, selector, action, registry=registry, grants=grants, request_id=request_id,
        )
        claims = grants._unseal(context)
        _, access = _current_claims(claims, registry, grants)
        control.check()
        entry = access[0].entry if action != "sources" else None
        before = _registered_state(entry) if entry is not None else None
        response = execute_material_read(context, action, payload, registry=registry, grants=grants,
                                         audit=audit, control=control)
        if response.get("code") == "ACCESS_DENIED":
            return response
        try:
            if entry is not None:
                _check(_registered_state(entry) == before, "CONTENT_CHANGED")
        finally:
            _current_claims(claims, registry, grants)
            control.check()
        return response
    except MaterialError as error:
        if error.code == "ACCESS_DENIED":
            _deny(audit, "host", request_id, binding if isinstance(binding, HostBinding) else None,
                  selector.get("sourceId"), action)
        return _error(error.code)
    except Exception:
        return _error("BACKEND_UNAVAILABLE")


def execute_material_read(context, action, payload, *, registry, grants, audit, control=None):
    """Worker entry point. Authenticated contexts are required even for directory reads."""
    control = control or ReadControl()
    request_id, binding, selector = uuid4().hex, None, {}
    try:
        claims = grants._unseal(context)
        request_id = claims["requestId"]
        selector = claims["selector"]
        binding = grants.current(claims["binding"][0])
        _check(action in READ_ACTIONS and action == claims["action"], "ACCESS_DENIED")
        arguments = _validate(action, payload)
        _check(action == "sources" or selector == _selector(payload), "ACCESS_DENIED")
        binding, access = _current_claims(claims, registry, grants)
        control.check()
        try:
            if action == "sources":
                result = _envelope(_directory(access), selector)
                _check(len(_json(result)) <= MAX_REPLY, "RESPONSE_TOO_LARGE")
            else:
                result = _read_registered(access[0], action, arguments, control)
        finally:
            _current_claims(claims, registry, grants)
            control.check()
        return result
    except MaterialError as error:
        if error.code == "ACCESS_DENIED":
            _deny(audit, "worker", request_id, binding, selector.get("sourceId"), action)
        return _error(error.code)
    except Exception:
        return _error("BACKEND_UNAVAILABLE")



def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _path_state(root):
    root = Path(root)
    _check(root.is_absolute() and ".." not in root.parts and root.resolve(strict=True) == root, "ACCESS_DENIED")
    ancestors = []
    for directory in (*reversed(root.parents), root):
        info = directory.lstat()
        _check(stat.S_ISDIR(info.st_mode) and not _reparse(info), "ACCESS_DENIED")
        ancestors.append((info.st_dev, info.st_ino))
    files = []
    for name in ("manifest.json", "records.json"):
        info = (root / name).lstat()
        _check(stat.S_ISREG(info.st_mode) and not _reparse(info), "ACCESS_DENIED")
        files.append(_identity(info))
    return tuple(ancestors), tuple(files)


def _reparse(info):
    return bool(getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _read_file(path, expected, control):
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with open(path, "rb", opener=lambda name, _: os.open(name, flags)) as stream:
        before = os.fstat(stream.fileno())
        _check(stat.S_ISREG(before.st_mode) and not _reparse(before) and _identity(before) == expected,
               "CONTENT_CHANGED")
        _check(before.st_size <= MAX_SNAPSHOT, "SNAPSHOT_TOO_LARGE")
        body = bytearray()
        while chunk := stream.read(256 * 1024):
            control.check()
            body.extend(chunk)
            _check(len(body) <= MAX_SNAPSHOT, "SNAPSHOT_TOO_LARGE")
        _check(_identity(os.fstat(stream.fileno())) == expected and len(body) == before.st_size,
               "CONTENT_CHANGED")
        return body


def _records(entry, state, control):
    root = Path(entry.root)
    try:
        manifest_bytes = _read_file(root / "manifest.json", state[1][0], control)
        record_bytes = _read_file(root / "records.json", state[1][1], control)
        _check(_sha(manifest_bytes) == entry.manifest_digest and _sha(record_bytes) == entry.digest,
               "CONTENT_CHANGED")
        manifest = _load(manifest_bytes.decode("utf-8"))
        rows = _load(record_bytes.decode("utf-8"), source_numbers=True)
        _check(isinstance(manifest, dict) and manifest.get("schema_version") == "scicrucible-material-export/1.0"
               and isinstance(manifest.get("output_files"), dict)
               and manifest["output_files"].get("records.json") == entry.digest
               and isinstance(rows, list) and type(manifest.get("included")) is int
               and manifest["included"] == len(rows), "CONTENT_CHANGED")
        ids = [row.get("record_id") if isinstance(row, dict) else None for row in rows]
        _check(all(_text(id_) and len(id_) <= 1024 and id_.encode("utf-8") for id_ in ids)
               and len(set(ids)) == len(ids), "CONTENT_CHANGED")
        accuracy = manifest.get("physical_accuracy_verified")
        _check(accuracy is None or type(accuracy) is bool, "CONTENT_CHANGED")
        return rows, accuracy
    except (ValueError, RecursionError) as error:
        raise MaterialError("CONTENT_CHANGED") from error


def _is_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _property(column, raw):
    if not isinstance(raw, dict):
        raw = {}
    shape = raw.get("shape", "missing")
    value = raw.get("raw_value")
    unit, basis = raw.get("unit"), raw.get("basis")
    prop = {"fieldId": column.id, "shape": shape, "rawValue": value,
            "unit": unit, "basis": basis, "qualifier": raw.get("qualifier")}
    if isinstance(value, (_SourceFloat, _SourceInt)):
        prop["rawNumber"] = value.literal
    if shape == "missing" or value is None:
        reason = "missing"
    elif shape != "point":
        reason = "interval" if shape in ("interval", "range") else "shape"
    elif column.type == "number" and not _is_number(value):
        reason = "non_finite"
    elif unit != column.unit or basis != column.basis:
        reason = "incompatible"
    elif column.type != "number" and (not isinstance(value, str) or column.enum and value not in column.enum):
        reason = "invalid_value"
    else:
        reason = None
    if isinstance(value, (int, float)) and not isinstance(value, bool) and not _is_number(value):
        prop["rawValue"] = getattr(value, "literal", str(value))
    return (value if reason is None else None), reason, prop


def _project(entry, record, decision, fields, visible):
    identity = record.get("material_identity")
    _check(isinstance(identity, dict), "VERIFICATION_PENDING")
    composition = identity.get("composition")
    phases = composition.get("nominal") if isinstance(composition, dict) else None
    _check(isinstance(phases, list) and bool(phases)
           and all(isinstance(phase, dict) and _text(phase.get("formula")) for phase in phases),
           "VERIFICATION_PENDING")
    if len(phases) > 1:
        _check(all(_text(phase.get("role")) for phase in phases), "VERIFICATION_PENDING")
    formula = decision.formula or (phases[0]["formula"] if len(phases) == 1 else None)
    source_snapshot_id = record.get("source_snapshot_id")
    locator = record.get("source_record_locator")
    pointer = locator.get("pointer") if isinstance(locator, dict) else None
    _check(_text(formula) and decision.kind in KINDS and _text(decision.kind_evidence)
           and _text(source_snapshot_id) and isinstance(pointer, str) and pointer.startswith("/"),
           "VERIFICATION_PENDING")

    values, reasons, properties = {}, {}, []
    raw_properties = record.get("properties", {})
    _check(isinstance(raw_properties, dict), "VERIFICATION_PENDING")
    for column in fields:
        value, reason, prop = _property(column, raw_properties.get(column.property_key or column.id))
        _check(column.nullable or reason != "missing", "VERIFICATION_PENDING")
        values[column.id] = value
        if reason:
            reasons[column.id] = reason
        properties.append(prop)

    composition_text = ", ".join(
        f"{phase['formula']} ({phase['role']})" if _text(phase.get("role")) else phase["formula"]
        for phase in phases
    )
    row = {"id": decision.id, "formula": formula, "kind": decision.kind, "compositionText": composition_text,
           "values": values, "axisReasons": reasons, "recordSource": entry.source_id,
           "recordVersion": entry.snapshot_id, "source_snapshot_id": source_snapshot_id,
           "source_record_locator": {"pointer": pointer}}
    raw_text = record.get("raw_text") if "@rawText" in visible else None
    detail = {"row": row, "properties": properties,
              "conditions": record.get("conditions", identity.get("test") or {}) if "@conditions" in visible else {},
              "evidenceRefs": [decision.kind_evidence] if "@evidenceRefs" in visible else [],
              "recordSource": entry.source_id, "recordVersion": entry.snapshot_id,
              "source_snapshot_id": source_snapshot_id, "source_record_locator": {"pointer": pointer},
              "rawText": raw_text if isinstance(raw_text, str) else None,
              "rawKind": "text" if isinstance(raw_text, str) else "structured"}
    material_id = identity.get("material_id")
    return detail, ("sourceMaterialId", material_id) if _text(material_id) else ("exactFormula", formula)


def _verified_source(access, records, accuracy, control):
    entry, visible = access.entry, access.fields
    fields = tuple(column for column in entry.fields if column.id in visible)
    descriptor = {
        "verification": {"state": "pending", "mappingVersion": entry.mapping_version},
        "mappingVersion": entry.mapping_version, "date": entry.date, "counts": None,
        "materialKey": None, "fields": [], "coverage": None,
        "provenance": {"physical_accuracy_verified": accuracy}, "features": ["describe"] if "describe" in access.actions else [],
    }
    checks = entry.verification
    if checks is None or (checks.source_id, checks.snapshot_id, checks.digest, checks.mapping_version) != (
        entry.source_id, entry.snapshot_id, entry.digest, entry.mapping_version,
    ):
        return MaterialSource(entry.selector(), descriptor, {})
    by_id = {row.id: row for row in checks.rows}
    if len(by_id) != len(checks.rows) or by_id.keys() != {row["record_id"] for row in records}:
        return MaterialSource(entry.selector(), descriptor, {})

    details, material_keys, rejected = {}, set(), Counter()
    try:
        for record in records:
            control.check()
            decision = by_id[record["record_id"]]
            if decision.state == "reject" and _identifier(decision.reason):
                rejected[decision.reason] += 1
            elif decision.state == "pass":
                detail, material_key = _project(entry, record, decision, fields, visible)
                details[decision.id] = detail
                material_keys.add(material_key)
            else:
                raise MaterialError("VERIFICATION_PENDING")
    except MaterialError as error:
        if error.code != "VERIFICATION_PENDING":
            raise
        return MaterialSource(entry.selector(), descriptor, {})

    _complete_descriptor(descriptor, fields, details, material_keys, rejected, access.actions & DATA_ACTIONS)
    return MaterialSource(entry.selector(), descriptor, details)


def _complete_descriptor(descriptor, fields, details, keys, rejected, actions):
    experiment = sum(detail["row"]["kind"] == "experiment" for detail in details.values())
    records = len(details)
    excluded = sum(rejected.values())
    coverage = {}
    for column in fields:
        reasons = Counter(row["row"]["axisReasons"].get(column.id) for row in details.values())
        valid, missing = reasons.pop(None, 0), reasons.get("missing", 0)
        coverage[column.id] = {"valid": valid, "missing": missing, "excluded": records - valid,
                               "reasons": dict(reasons)}
    key_types = {kind for kind, _ in keys}
    material_key = "sourceMaterialId" if key_types == {"sourceMaterialId"} else (
        "sourceMaterialIdOrExactFormula" if "sourceMaterialId" in key_types else "exactFormula"
    )
    descriptor["verification"]["state"] = "complete"
    descriptor.update(
        materialKey=material_key, fields=[column.public() for column in fields], features=sorted(actions),
        counts={"inputRecords": records + excluded, "rejectedRows": excluded, "materials": len(keys),
                "records": records, "experiment": experiment, "theory": records - experiment, "fields": len(fields)},
        coverage={"fields": coverage, "rejectedReasons": dict(rejected)},
    )


def _registered_state(entry):
    try:
        return _path_state(entry.root)
    except FileNotFoundError as error:
        raise MaterialError("CONTENT_CHANGED") from error
    except OSError as error:
        raise MaterialError("BACKEND_UNAVAILABLE") from error


def _read_registered(access, action, arguments, control):
    entry = access.entry
    before = _registered_state(entry)
    try:
        records, accuracy = _records(entry, before, control)
        source = _verified_source(access, records, accuracy, control)
        result = _envelope(getattr(source, action)(**arguments), entry.selector())
        _check(len(_json(result)) <= MAX_REPLY, "ROW_TOO_LARGE" if action == "get" else "RESPONSE_TOO_LARGE")
    finally:
        _check(_registered_state(entry) == before, "CONTENT_CHANGED")
    return result



def _matches(row, predicate):
    if "kind" in predicate and row["kind"] != predicate["kind"]:
        return False
    text = predicate["text"].casefold()
    return not text or any(text in row[key].casefold() for key in ("id", "formula", "compositionText"))


def select_axis_values(row, x, y=None):
    result = {"eligible": True}
    for axis, field_id in (("x", x), ("y", y)):
        if field_id is None:
            continue
        value = row["values"].get(field_id)
        reason = row.get("axisReasons", {}).get(field_id)
        if not _is_number(value):
            reason = reason or ("missing" if value is None else "non_finite")
        if reason is not None:
            return {"eligible": False, "reason": reason}
        result[axis] = value
    return result


def _interpolate(lo, hi, ratio):
    if lo < 0 < hi:
        return (1 - ratio) * lo + ratio * hi
    return lo + (hi - lo) * ratio


def _edges(values, bins):
    if not values:
        return []
    lo, hi = min(values), max(values)
    if lo == hi:
        return [lo, hi]
    return sorted({lo, hi, *(_interpolate(lo, hi, n / bins) for n in range(1, bins))})


def _median(values):
    if not values:
        return None
    values.sort()
    middle = len(values) // 2
    if len(values) % 2:
        return values[middle]
    lo, hi = values[middle - 1], values[middle]
    if isinstance(lo, int) and isinstance(hi, int):
        return (lo + hi) / 2
    return _interpolate(lo, hi, 0.5)


class MaterialSource:
    """One private, fixed-version projection. Callers receive fresh data objects."""

    def __init__(self, selector, descriptor, details):
        self.selector = copy.deepcopy(selector)
        self._descriptor = descriptor
        self._details = details

    def describe(self):
        return copy.deepcopy(self._descriptor)

    def _ready(self):
        _check(self._descriptor["verification"]["state"] == "complete", "VERIFICATION_PENDING")

    def _matching(self, predicate):
        return [detail["row"] for detail in self._details.values() if _matches(detail["row"], predicate)]

    def query(self, *, filter=None, limit=60, offset=0, sample="none"):
        self._ready()
        predicate = _query_arguments(filter, limit, offset, sample)
        matched = self._matching(predicate)
        total = len(matched)
        if sample != "none":
            digest, seed = self.selector["digest"], sample["seed"]
            matched.sort(key=lambda row: (_sha(_json([digest, seed, row["id"]])), row["id"].encode("utf-8")))
            matched = matched[:sample["size"]]
        matched.sort(key=lambda row: row["id"].encode("utf-8"))

        selected = len(matched)
        result = {"rows": [], "total": total, "selectedTotal": selected, "offset": offset,
                  "nextOffset": None, "sample": sample}
        row_size = 0
        for row in matched[offset:offset + limit]:
            next_offset = offset + len(result["rows"]) + 1
            result["nextOffset"] = next_offset if next_offset < selected else None
            empty_page = result | {"rows": []}
            candidate = row_size + len(_json(row)) + bool(result["rows"])
            if len(_json(_envelope(empty_page, self.selector))) + candidate > MAX_REPLY:
                _check(bool(result["rows"]), "ROW_TOO_LARGE")
                result["nextOffset"] = next_offset - 1
                break
            row_size = candidate
            result["rows"].append(row)
        return copy.deepcopy(result)

    def get(self, id):
        self._ready()
        _check(_text(id) and len(id) <= 1024)
        _check(id in self._details, "RECORD_NOT_FOUND")
        return copy.deepcopy(self._details[id])

    def aggregate(self, *, type, x, y=None, bins=10, groupBy=None, filter=None):
        self._ready()
        arguments = {"type": type, "x": x, "y": y, "bins": bins, "groupBy": groupBy}
        _validate("aggregate", self.selector | arguments)
        numeric = {column["id"] for column in self._descriptor["fields"] if column["type"] == "number"}
        _check(x in numeric and (y is None or y in numeric))
        matched = self._matching(_filter({} if filter is None else filter))
        points, reasons = [], Counter()
        for row in matched:
            point = select_axis_values(row, x, y)
            if point["eligible"]:
                points.append((row["kind"], point["x"], point.get("y")))
            else:
                reasons[point["reason"]] += 1

        edges = _edges([x_value for _, x_value, _ in points], bins)
        keys = KINDS if groupBy == "kind" else ("all",)
        groups = {key: [[] for _ in range(max(0, len(edges) - 1))] for key in keys}
        for kind, x_value, y_value in points:
            index = min(len(edges) - 2, bisect.bisect_right(edges, x_value) - 1)
            groups[kind if groupBy == "kind" else "all"][index].append(y_value)
        return {
            "type": type, "x": x, "y": y, "matched": len(matched), "valid": len(points),
            "excluded": sum(reasons.values()), "reasons": dict(reasons), "edges": edges,
            "groups": [
                {"key": key, "bins": [
                    {"lo": edges[i], "hi": edges[i + 1], "rightClosed": i == len(boxes) - 1,
                     "n": len(values), "median": _median(values) if type == "trend" else None}
                    for i, values in enumerate(boxes)
                ]}
                for key, boxes in groups.items()
            ],
        }



EXCHANGE_SCHEMA = "workbench-materials/1.0"
TRANSFER_ENCODING = {"text": "apostrophe-v1", "complex": "json-v1"}
CSV_META = ("_schema", "_schema_version", "_snapshot", "_source", "_source_id", "_digest",
            "_mapping_version", "_filter", "_fields")
ROW_TEXT = ("id", "formula", "kind", "compositionText", "recordSource", "recordVersion", "source_snapshot_id")
ROW_JSON = ("source_record_locator", "properties", "conditions", "evidenceRefs", "importedFrom")
CSV_FIXED = (*CSV_META, *ROW_TEXT, *ROW_JSON, "rawText", "rawKind")
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
CSV_SEPARATOR = re.compile(r'[",\r\n]')
CSV_NEWLINE = re.compile(r"\r\n|\r|\n")


def _exchange_fields(fields):
    _check(isinstance(fields, list))
    output = []
    for column in fields:
        _check(isinstance(column, dict) and column.keys() == {
            "id", "label", "type", "role", "unit", "basis", "nullable", "enum",
        })
        _check(_identifier(column["id"]) and column["id"] not in (*CSV_FIXED, "_meta", "values", "axisReasons")
               and _text(column["label"]) and _text(column["role"]) and column["type"] in ("number", "text", "enum")
               and (column["unit"] is None or _text(column["unit"]))
               and (column["basis"] is None or _text(column["basis"]))
               and type(column["nullable"]) is bool and isinstance(column["enum"], list)
               and all(isinstance(value, str) for value in column["enum"]))
        output.append(Field(**(column | {"enum": tuple(column["enum"])})))
    _check(len({column.id for column in output}) == len(output))
    return tuple(output)


def _metadata(selector, descriptor, predicate):
    return {
        "schema": EXCHANGE_SCHEMA, "schema_version": 1, **selector,
        "mappingVersion": descriptor["mappingVersion"], "filter": predicate,
        "fields": descriptor["fields"], "encoding": TRANSFER_ENCODING.copy(),
    }


def _check_metadata(meta):
    _check(isinstance(meta, dict) and meta.keys() == {
        "schema", "schema_version", "sourceId", "snapshotId", "digest", "mappingVersion", "filter", "fields", "encoding",
    })
    _check(meta["schema"] == EXCHANGE_SCHEMA and type(meta["schema_version"]) is int and meta["schema_version"] == 1
           and meta["encoding"] == TRANSFER_ENCODING and _identifier(meta["mappingVersion"]))
    _selector(meta)
    _filter(meta["filter"])
    return _exchange_fields(meta["fields"])


def _csv_bytes(cells):
    buffer = io.StringIO(newline="")
    csv.writer(buffer, lineterminator="\r\n").writerow(cells)
    return buffer.getvalue().encode("utf-8")


def _csv_text(value):
    _check(value is None or isinstance(value, str))
    return "" if value is None else "'" + value


def _csv_json(value):
    return _json(value).decode("utf-8") if value is not None else ""


def _flatten(detail):
    return detail["row"] | {key: detail.get(key) for key in (*ROW_JSON, "rawText", "rawKind")
                            if key != "source_record_locator"}


def _csv_record(record, meta, columns):
    values = record["values"]
    properties = {prop["fieldId"]: prop for prop in record["properties"]}
    cells = [
        _csv_text(meta["schema"]), meta["schema_version"], _csv_text(meta["snapshotId"]),
        _csv_text(meta["sourceId"]), _csv_text(record["id"]), _csv_text(meta["digest"]),
        _csv_text(meta["mappingVersion"]), _csv_json(meta["filter"]), _csv_json(meta["fields"]),
        *(_csv_text(record.get(key)) for key in ROW_TEXT), *(_csv_json(record.get(key)) for key in ROW_JSON),
        _csv_text(record.get("rawText")), _csv_text(record.get("rawKind")),
    ]
    for column in columns:
        value = values.get(column.id)
        if column.type == "number" and value is not None:
            _check(_is_number(value))
            literal = properties.get(column.id, {}).get("rawNumber")
            if isinstance(literal, str) and NUMBER.fullmatch(literal) and float(literal) == value:
                cells.append(literal)
            else:
                cells.append(_json(value).decode("utf-8"))
        else:
            cells.append(_csv_text(value))
    return _csv_bytes(cells)


def encode_records(rows, metadata, format, *, signal=None):
    """Encode full detail projections into a bounded exchange file in memory."""
    columns = _check_metadata(metadata)
    _check(format in ("csv", "jsonl"))
    control = signal or ReadControl()
    control.check()
    if format == "csv":
        body = bytearray(b"\xef\xbb\xbf" + _csv_bytes([*CSV_FIXED, *(column.id for column in columns)]))
    else:
        body = bytearray(_json({"_meta": metadata}) + b"\n")
    _check(len(body) <= MAX_SNAPSHOT, "SNAPSHOT_TOO_LARGE")
    for detail in rows:
        control.check()
        record = _flatten(detail)
        encoded = _csv_record(record, metadata, columns) if format == "csv" else _json(record) + b"\n"
        _check(len(body) + len(encoded) <= MAX_SNAPSHOT, "SNAPSHOT_TOO_LARGE")
        body.extend(encoded)
    control.check()
    return bytes(body)


def _read_transfer(reader, action, selector, control, **arguments):
    control.check()
    response = reader(action, selector | arguments)
    control.check()
    _check(isinstance(response, dict), "BACKEND_UNAVAILABLE")
    if response.get("status") != "ok":
        allowed = {"ACCESS_DENIED", "BACKEND_UNAVAILABLE", "VERIFICATION_PENDING", "CONTENT_CHANGED",
                   "SOURCE_UNBOUND", "ROW_TOO_LARGE", "SNAPSHOT_TOO_LARGE", "RESPONSE_TOO_LARGE"}
        code = response.get("code")
        raise MaterialError(code if isinstance(code, str) and code in allowed else "CONTENT_CHANGED")
    _check(response.get("schema_version") == 1 and all(response.get(k) == v for k, v in selector.items())
           and isinstance(response.get("data"), dict), "CONTENT_CHANGED")
    return response["data"]


def _walk_transfer(reader, selector, predicate, control):
    offset, total, ids, size = 0, None, set(), 0
    while True:
        page = _read_transfer(reader, "query", selector, control, filter=predicate, offset=offset,
                              limit=60, sample="none")
        rows, returned_total, next_offset = (page.get(key) for key in ("rows", "total", "nextOffset"))
        _check(isinstance(rows, list) and len(rows) <= 60 and _int(returned_total, 0, SAFE_INTEGER)
               and (total is None or total == returned_total) and page.get("selectedTotal") == returned_total
               and page.get("offset") == offset and page.get("sample") == "none", "CONTENT_CHANGED")
        total = returned_total
        end = offset + len(rows)
        _check(end <= total and ((end == total and next_offset is None)
                                 or (end < total and end > offset and next_offset == end)), "CONTENT_CHANGED")
        for row in rows:
            _check(isinstance(row, dict) and _text(row.get("id")) and row["id"] not in ids, "CONTENT_CHANGED")
            detail = _read_transfer(reader, "get", selector, control, id=row["id"])
            _check(detail.get("row") == row and isinstance(detail.get("properties"), list), "CONTENT_CHANGED")
            size += len(_json(detail))
            _check(size <= MAX_SNAPSHOT, "SNAPSHOT_TOO_LARGE")
            ids.add(row["id"])
            yield detail
        if next_offset is None:
            _check(len(ids) == total, "CONTENT_CHANGED")
            return
        offset = next_offset


def _descriptor_for_transfer(reader, selector, control):
    descriptor = _read_transfer(reader, "describe", selector, control)
    _check(descriptor.get("verification", {}).get("state") == "complete", "VERIFICATION_PENDING")
    _check(_identifier(descriptor.get("mappingVersion")), "CONTENT_CHANGED")
    return descriptor


def export_snapshot(reader, selector, *, filter=None, format, signal=None):
    """Traverse an exact snapshot using a scope-bound reader and cancellation signal."""
    _check(isinstance(selector, dict) and selector.keys() == SELECTOR_KEYS)
    selector = _selector(selector)
    control = signal or ReadControl()
    descriptor = _descriptor_for_transfer(reader, selector, control)
    predicate = _filter({} if filter is None else filter)
    metadata = _metadata(selector, descriptor, predicate)
    row_count = 0

    def counted_rows():
        nonlocal row_count
        for detail in _walk_transfer(reader, selector, predicate, control):
            row_count += 1
            yield detail

    blob = encode_records(counted_rows(), metadata, format, signal=control)
    _check(_descriptor_for_transfer(reader, selector, control) == descriptor, "CONTENT_CHANGED")
    control.check()
    return {"blob": blob, "filename": f"{selector['sourceId']}-{selector['snapshotId']}.{format}",
            "rowCount": row_count}



ALIASES = {
    "id": ("id", "编号", "记录编号"), "formula": ("formula", "化学式", "配方"),
    "kind": ("kind", "类型", "记录类型"), "compositionText": ("compositionText", "成分", "组成"),
}
KIND_ALIASES = {"experiment": "experiment", "实验": "experiment", "theory": "theory", "理论": "theory"}


def _csv_rows(text):
    if not text:
        return
    start, position, line = 0, 0, 1
    fields = []
    while True:
        if text.startswith('"', position):
            value_start = position + 1
            quote = text.find('"', value_start)
            while quote != -1 and text.startswith('""', quote):
                quote = text.find('"', quote + 2)
            _check(quote != -1)
            fields.append(text[value_start:quote].replace('""', '"'))
            position = quote + 1
        else:
            separator = CSV_SEPARATOR.search(text, position)
            end = separator.start() if separator else len(text)
            fields.append(text[position:end])
            position = end
        if position == len(text):
            yield line, fields, text[start:position]
            return
        if text[position] == ",":
            position += 1
            continue
        newline = CSV_NEWLINE.match(text, position)
        _check(newline is not None)
        raw = text[start:position]
        yield line, fields, raw
        position = newline.end()
        if position == len(text):
            return
        line += sum(1 for _ in CSV_NEWLINE.finditer(raw)) + 1
        start, fields = position, []


def _decode_text(cell):
    if cell == "":
        return None
    _check(cell.startswith("'"))
    return cell[1:]


def _decode_json(cell):
    return _load(cell) if cell else None


def _decode_number(cell):
    _check(isinstance(cell, str) and NUMBER.fullmatch(cell) is not None)
    number = int(cell) if re.fullmatch(r"[+-]?[0-9]+", cell) else _SourceFloat(cell)
    _check(_is_number(number))
    return number


def _typed_csv_row(cells, columns):
    meta = {
        "schema": _decode_text(cells["_schema"]),
        "schema_version": _decode_json(cells["_schema_version"]),
        "snapshotId": _decode_text(cells["_snapshot"]),
        "sourceId": _decode_text(cells["_source"]),
        "digest": _decode_text(cells["_digest"]),
        "mappingVersion": _decode_text(cells["_mapping_version"]),
        "filter": _decode_json(cells["_filter"]), "fields": _decode_json(cells["_fields"]),
        "encoding": TRANSFER_ENCODING.copy(),
    }
    _check_metadata(meta)
    _check(set(cells) == {*CSV_FIXED, *(column.id for column in columns)})
    row = {key: _decode_text(cells[key]) for key in (*ROW_TEXT, "rawText", "rawKind")}
    row.update({key: _decode_json(cells[key]) for key in ROW_JSON})
    row["values"] = {column.id: (
        _decode_number(cells[column.id]) if cells[column.id] and column.type == "number"
        else _decode_text(cells[column.id])
    ) for column in columns}
    _check(row["id"] == _decode_text(cells["_source_id"]))
    return row, meta


def _validate_native_row(row, columns):
    _check(isinstance(row, dict) and row.keys() <= {*ROW_TEXT, *ROW_JSON, "values", "axisReasons", "rawText", "rawKind"})
    _check(all(_text(row.get(key)) for key in ("id", "formula", "kind", "recordSource", "recordVersion", "source_snapshot_id"))
           and len(row["id"]) <= 1024 and row["kind"] in KINDS and isinstance(row.get("compositionText"), str)
           and (row.get("rawText") is None or isinstance(row["rawText"], str)))
    locator = row.get("source_record_locator")
    _check(isinstance(locator, dict) and isinstance(locator.get("pointer"), str) and locator["pointer"].startswith("/"))
    properties = row.get("properties")
    _check(isinstance(properties, list) and all(isinstance(prop, dict) for prop in properties))
    by_field = {prop.get("fieldId"): prop for prop in properties}
    ids = {column.id for column in columns}
    _check(len(by_field) == len(properties) and by_field.keys() == ids
           and isinstance(row.get("values"), dict) and row["values"].keys() == ids)
    values, reasons, normalized, warnings = {}, {}, [], []
    for column in columns:
        prop = by_field[column.id]
        _check(prop.keys() <= {"fieldId", "shape", "rawValue", "rawNumber", "unit", "basis", "qualifier"}
               and _text(prop.get("shape")) and "rawValue" in prop
               and all(prop.get(key) is None or isinstance(prop[key], str) for key in ("unit", "basis", "rawNumber")))
        raw = {"shape": prop["shape"], "raw_value": prop["rawValue"], **{key: prop.get(key)
               for key in ("unit", "basis", "qualifier")}}
        if "rawNumber" in prop:
            literal = prop["rawNumber"]
            _check(isinstance(literal, str) and NUMBER.fullmatch(literal))
            if column.type == "number" and prop["shape"] == "point" and isinstance(prop["rawValue"], str):
                _check(prop["rawValue"] == literal and not math.isfinite(float(literal)))
                raw["raw_value"] = _SourceFloat(literal)
            else:
                _check(_decode_number(literal) == prop["rawValue"])
        value, reason, item = _property(column, raw)
        _check((column.nullable or reason != "missing") and row["values"][column.id] == value)
        values[column.id] = value
        if reason:
            reasons[column.id] = reason
        if "rawNumber" in prop:
            item["rawNumber"] = prop["rawNumber"]
        normalized.append(item)
        if reason == "incompatible":
            warnings.append((column.id, "UNIT_OR_BASIS_MISMATCH"))
    if "axisReasons" in row:
        _check(row["axisReasons"] == reasons)
    public = {key: row[key] for key in ROW_TEXT}
    public.update(values=values, axisReasons=reasons, source_record_locator=locator)
    detail = {key: row[key] for key in ("recordSource", "recordVersion", "source_snapshot_id", "source_record_locator")}
    detail.update(row=public, properties=normalized, conditions=row.get("conditions") or {},
                  evidenceRefs=row.get("evidenceRefs") or [], rawText=row.get("rawText"),
                  rawKind="text" if row.get("rawText") is not None else "structured")
    if row.get("importedFrom") is not None:
        detail["importedFrom"] = row["importedFrom"]
    _json(detail)
    return detail, warnings


def _external_mapping(headers, requested, columns):
    aliases = ALIASES | {column.id: (column.id, column.label) for column in columns}
    if requested is None:
        result = {}
        for target, candidates in aliases.items():
            matches = [key for key in headers if key in candidates]
            if len(matches) == 1:
                result[target] = matches[0]
        return result
    allowed = set(aliases) | {f"{column.id}.{key}" for column in columns for key in ("unit", "basis")}
    _check(isinstance(requested, dict) and requested.keys() <= allowed
           and all(isinstance(value, str) and value in headers for value in requested.values()))
    return requested.copy()


def _external_row(cells, mapping, columns, line, file_digest):
    def read(key):
        return cells.get(mapping.get(key), "")

    issues = [(key, "REQUIRED") for key in ("id", "formula", "kind") if not _text(read(key))]
    kind = KIND_ALIASES.get(read("kind").strip().casefold())
    if kind is None and _text(read("kind")):
        issues.append(("kind", "UNKNOWN_KIND"))
    id_, formula = read("id"), read("formula")
    if len(id_) > 1024:
        issues.append(("id", "INVALID_ID"))
    values, reasons, properties = {}, {}, []
    for column in columns:
        cell = read(column.id)
        unit = read(f"{column.id}.unit") or column.unit
        basis = read(f"{column.id}.basis") or column.basis
        value = cell if cell else None
        if cell and column.type == "number":
            try:
                value = _decode_number(cell)
            except (MaterialError, ValueError, OverflowError):
                issues.append((column.id, "INVALID_NUMBER"))
            if unit != column.unit or basis != column.basis:
                issues.append((column.id, "UNIT_OR_BASIS_MISMATCH"))
        if value is None and not column.nullable:
            issues.append((column.id, "REQUIRED"))
        value, reason, prop = _property(column, {"shape": "missing" if value is None else "point",
            "raw_value": value, "unit": unit, "basis": basis})
        if reason:
            reasons[column.id] = reason
        if reason == "invalid_value":
            issues.append((column.id, "INVALID_VALUE"))
        if cell and column.type == "number" and _is_number(value):
            prop["rawNumber"] = cell
        values[column.id] = value
        properties.append(prop)
    provenance = {"recordSource": "session-import", "recordVersion": file_digest,
                  "source_snapshot_id": file_digest, "source_record_locator": {"pointer": f"/rows/{line}"}}
    row = {"id": id_, "formula": formula, "kind": kind, "compositionText": read("compositionText") or formula,
           "values": values, "axisReasons": reasons, **provenance}
    return {"row": row, "properties": properties, "conditions": {}, "evidenceRefs": [],
            "rawText": None, "rawKind": "structured", **provenance}, issues


def preview_import(file, mapping=None, baseline=None, signal=None, *, format, columns=()):
    """Parse an explicit file selection and check IDs against a full in-memory baseline."""
    control = signal or ReadControl()
    control.check()
    _check(type(file) is bytes and format in ("csv", "jsonl"))
    _check(len(file) <= MAX_SNAPSHOT, "SNAPSHOT_TOO_LARGE")
    file_digest = _sha(file)
    baseline_digest = baseline.selector["digest"] if baseline is not None else None
    if baseline is not None:
        baseline._ready()
    baseline_ids = baseline._details.keys() if baseline is not None else set()
    try:
        text = file.decode("utf-8-sig")
    except UnicodeError as error:
        raise MaterialError("INVALID_PARAMETER") from error
    fields, meta, mapped, issues, preview_rows, id_groups = tuple(columns), None, {}, [], [], defaultdict(list)

    def add(line, raw, detail=None, errors=(), warnings=(), row_id=None):
        entry = {"line": line, "rawText": raw, "detail": detail, "selectable": not errors and detail is not None}
        preview_rows.append(entry)
        for category, records in (("error", errors), ("warning", warnings)):
            issues.extend({"line": line, "column": column, "code": code, "severity": category}
                          for column, code in records)
        id_ = detail["row"]["id"] if detail is not None else row_id
        if _text(id_):
            id_groups[id_].append(entry)

    if format == "csv":
        records = _csv_rows(text)
        header = next(records, None)
        _check(header is not None)
        _, names, _ = header
        _check(all(_text(name) for name in names) and len(set(names)) == len(names))
        native = "_schema" in names
        if native:
            _check(set(CSV_FIXED) <= set(names) and mapping is None and not columns)
        else:
            fields = _exchange_fields([column.public() for column in fields])
            mapped = _external_mapping(names, mapping, fields)
        for line, cells, raw in records:
            control.check()
            data = dict(zip(names, cells))
            row_id = data.get("id" if native else mapped.get("id"))
            if native:
                row_id = row_id[1:] if isinstance(row_id, str) and row_id.startswith("'") else None
            if len(cells) != len(names):
                add(line, raw, errors=[(None, "COLUMN_COUNT")], row_id=row_id)
                continue
            if not native:
                detail, errors = _external_row(data, mapped, fields, line, file_digest)
                add(line, raw, detail, errors=errors)
                continue
            try:
                row_fields = _exchange_fields(_decode_json(data["_fields"]))
                record, row_meta = _typed_csv_row(data, row_fields)
                _check(meta is None or row_meta == meta)
                detail, warnings = _validate_native_row(record, row_fields)
                meta, fields = row_meta, row_fields
                add(line, raw, detail, warnings=warnings)
            except (MaterialError, ValueError, TypeError, RecursionError, OverflowError):
                add(line, raw, errors=[(None, "INVALID_RECORD")], row_id=row_id)
        if native and not preview_rows:
            issues.append({"line": None, "column": None, "code": "EMPTY_CSV_NO_ROW_PROVENANCE", "severity": "info"})
    else:
        _check(mapping is None and not columns)
        lines = iter(enumerate(text.split("\n"), 1))
        _, first = next(lines)
        try:
            header = _load(first)
            _check(isinstance(header, dict) and header.keys() == {"_meta"})
            meta = header["_meta"]
            fields = _check_metadata(meta)
        except (ValueError, RecursionError) as error:
            raise MaterialError("INVALID_PARAMETER") from error
        last = text.count("\n") + 1
        for line, raw in lines:
            control.check()
            raw = raw.removesuffix("\r")
            if line == last and not raw:
                break
            row_id = None
            try:
                record = _load(raw, source_numbers=True)
                row_id = record.get("id") if isinstance(record, dict) else None
                detail, warnings = _validate_native_row(record, fields)
                add(line, raw, detail, warnings=warnings)
            except (MaterialError, ValueError, TypeError, RecursionError, OverflowError):
                add(line, raw, errors=[(None, "INVALID_RECORD")], row_id=row_id)

    for id_, group in id_groups.items():
        control.check()
        for code, conflict in (("DUPLICATE_ID", len(group) > 1), ("BASELINE_CONFLICT", id_ in baseline_ids)):
            if conflict:
                for entry in group:
                    entry["selectable"] = False
                    issues.append({"line": entry["line"], "column": "id", "code": code, "severity": "error"})
    public_fields = [column.public() for column in fields]
    preview_key = _sha(_json([baseline_digest, file_digest, format, mapped, public_fields], sort_keys=True))
    control.check()
    return {"fileDigest": file_digest, "baselineDigest": baseline_digest, "previewKey": preview_key,
            "rows": preview_rows, "issues": issues, "selectedIds": [], "fields": public_fields,
            "mapping": mapped, "metadata": meta}



def _merged_source(preview, baseline, ids):
    fields = {}
    details = dict(baseline._details) if baseline is not None else {}
    if baseline is not None:
        fields.update((column.id, column) for column in _exchange_fields(baseline._descriptor["fields"]))
    for column in _exchange_fields(preview["fields"]):
        _check(fields.get(column.id, column) == column, "INVALID_PARAMETER")
        fields[column.id] = column

    selected = {item["detail"]["row"]["id"]: item for item in preview["rows"] if item["selectable"]}
    _check(ids and set(ids) <= selected.keys())
    digest = _sha(_json([preview["baselineDigest"], preview["fileDigest"], preview["mapping"],
                         preview["fields"], ids], sort_keys=True))
    selector = {"sourceId": "session", "snapshotId": digest, "digest": digest}
    for id_ in ids:
        entry = selected[id_]
        detail = copy.deepcopy(entry["detail"])
        row = detail["row"]
        original = {key: row[key] for key in ("recordSource", "recordVersion", "source_snapshot_id", "source_record_locator")}
        provenance = {"recordSource": "session-import", "recordVersion": preview["fileDigest"],
                      "source_snapshot_id": preview["fileDigest"], "source_record_locator": {"pointer": f"/rows/{entry['line']}"}}
        if preview["metadata"] is not None:
            detail["importedFrom"] = original
        row.update(provenance)
        detail.update(provenance)
        details[id_] = detail

    material_keys = set()
    size = 0
    for id_, detail in details.items():
        row = detail["row"]
        absent = fields.keys() - row["values"].keys()
        if absent:
            detail = copy.deepcopy(detail)
            details[id_] = detail
            row = detail["row"]
            for column in fields.values():
                if column.id in absent:
                    row["values"][column.id] = None
                    row["axisReasons"][column.id] = "missing"
                    detail["properties"].append(_property(column, None)[2])
        material_keys.add(("exactFormula", row["formula"]))
        size += len(_json(detail))
        _check(size <= MAX_SNAPSHOT, "SNAPSHOT_TOO_LARGE")
    descriptor = {
        "verification": {"state": "complete", "mappingVersion": "session-v1"}, "mappingVersion": "session-v1",
        "date": None, "provenance": {"physical_accuracy_verified": None,
                                    "parentDigest": preview["baselineDigest"], "fileDigest": preview["fileDigest"]},
    }
    _complete_descriptor(descriptor, tuple(fields.values()), details, material_keys, {}, DATA_ACTIONS)
    _check(len(_json(_envelope(descriptor, selector))) <= MAX_REPLY, "RESPONSE_TOO_LARGE")
    return MaterialSource(selector, descriptor, details), size


class MaterialSession:
    """Session-only imports. Live reads use no retained data cache."""

    def __init__(self, binding, *, registry, grants, audit):
        self._registry, self._grants, self._audit = registry, grants, audit
        self._binding = None
        self._generation = 0
        self._preview = None
        self._snapshots = {}
        self._size = 0
        self.change_binding(binding)

    def _clear_locked(self):
        self._generation += 1
        self._preview = None
        self._snapshots.clear()
        self._size = 0

    def change_binding(self, binding):
        with self._grants._lock:
            if binding is self._binding:
                return
            _check(binding is None or (
                isinstance(binding, HostBinding) and self._grants.current(binding.handle) is binding
            ), "ACCESS_DENIED")
            if self._binding is not None:
                self._grants.revoke_binding(self._binding)
            self._clear_locked()
            self._binding = binding
            if binding is not None:
                self._grants._listeners[binding.handle].add(self._clear_locked)

    def close(self):
        self.change_binding(None)

    def _check_binding(self):
        binding = self._binding
        _check(binding is not None and self._grants.current(binding.handle) is binding, "ACCESS_DENIED")
        return binding

    def _check_generation(self, generation):
        binding = self._check_binding()
        _check(generation == self._generation, "ACCESS_DENIED")
        return binding

    def _dependencies(self, binding, selector):
        # Require all three actions independently. Their projected field scope must
        # agree, so that an imported copy cannot disclose detail-only fields.
        accesses = tuple(_access(self._registry, self._grants, binding, action, selector)[0]
                         for action in ("describe", "query", "get"))
        _check(accesses[0].fields == accesses[1].fields == accesses[2].fields, "ACCESS_DENIED")
        return accesses

    def _validate_dependencies(self, binding, accesses):
        if accesses:
            try:
                current = self._dependencies(binding, accesses[0].entry.selector())
                _check(current == accesses, "ACCESS_DENIED")
            except MaterialError:
                self._clear_locked()
                raise

    def _read_live(self, binding, action, payload, control):
        token = base64.urlsafe_b64encode(_json(payload)).decode("ascii").rstrip("=")
        return execute_material_command(
            binding, f"/materials {action} {token}", registry=self._registry,
            grants=self._grants, audit=self._audit, control=control,
        )

    def export_snapshot(self, selector, *, filter=None, format, signal=None):
        control = signal or ReadControl()
        _check(isinstance(selector, dict) and selector.keys() == SELECTOR_KEYS)
        selector = _selector(selector)
        is_session_copy = selector["sourceId"] == "session"
        with self._grants._lock:
            binding = self._check_binding()
            generation = self._generation
            if is_session_copy:
                _, dependencies = self._session_source(binding, selector)
            else:
                dependencies = self._dependencies(binding, selector)

        def reader(action, payload):
            if is_session_copy:
                arguments = {key: value for key, value in payload.items() if key not in SELECTOR_KEYS}
                return self.read(selector, action, arguments, signal=control)
            return self._read_live(binding, action, payload, control)

        result = export_snapshot(reader, selector, filter=filter, format=format, signal=control)
        with self._grants._lock:
            self._validate_dependencies(self._check_generation(generation), dependencies)
            control.check()
            return result

    def preview_import(self, file, mapping=None, baseline=None, signal=None, *, format, columns=()):
        control = signal or ReadControl()
        with self._grants._lock:
            binding = self._check_binding()
            generation = self._generation
            marker = object()
            self._preview = (marker,)
            base_source, dependencies = None, ()
            if baseline is not None:
                _check(isinstance(baseline, dict) and baseline.keys() == SELECTOR_KEYS)
                selector = _selector(baseline)
                if selector["sourceId"] == "session":
                    base_source, dependencies = self._session_source(binding, selector)
                else:
                    dependencies = self._dependencies(binding, selector)

        control.check()
        if base_source is None and dependencies:
            selector = dependencies[0].entry.selector()

            def reader(action, payload):
                return self._read_live(binding, action, payload, control)

            descriptor = _descriptor_for_transfer(reader, selector, control)
            details = {detail["row"]["id"]: detail for detail in
                       _walk_transfer(reader, selector, {"text": ""}, control)}
            _check(_descriptor_for_transfer(reader, selector, control) == descriptor, "CONTENT_CHANGED")
            base_source = MaterialSource(selector, descriptor, details)
        if base_source is not None:
            base_source._ready()
            size = 0
            for detail in base_source._details.values():
                control.check()
                size += len(_json(detail))
                _check(size <= MAX_SNAPSHOT, "SNAPSHOT_TOO_LARGE")
        result = preview_import(file, mapping, base_source, control, format=format, columns=columns)
        # Session generation and preview identity keep even a repeated A->B->A
        # selection from accepting a result from an earlier operation.
        public = copy.deepcopy(result)
        public["previewKey"] = result["previewKey"] = _sha(_json([result["previewKey"], uuid4().hex]))
        with self._grants._lock:
            binding = self._check_generation(generation)
            self._validate_dependencies(binding, dependencies)
            _check(self._preview == (marker,), "CONTENT_CHANGED")
            control.check()
            self._preview = (marker, result, base_source, dependencies)
            return public

    def confirm_import(self, preview_key, selected_ids, *, signal=None):
        control = signal or ReadControl()
        control.check()
        _check(isinstance(selected_ids, (list, tuple)) and all(_text(id_) for id_ in selected_ids))
        ids = sorted(set(selected_ids), key=lambda id_: id_.encode("utf-8"))
        with self._grants._lock:
            binding = self._check_binding()
            _check(self._preview is not None and len(self._preview) == 4
                   and preview_key == self._preview[1]["previewKey"], "ACCESS_DENIED")
            active = self._preview
            _, preview, base_source, dependencies = active
            self._validate_dependencies(binding, dependencies)
            generation = self._generation

        snapshot, size = _merged_source(preview, base_source, ids)
        digest = snapshot.selector["digest"]
        with self._grants._lock:
            binding = self._check_generation(generation)
            self._validate_dependencies(binding, dependencies)
            _check(active is self._preview, "ACCESS_DENIED")
            control.check()
            if digest not in self._snapshots:
                _check(self._size + size <= MAX_SNAPSHOT, "SNAPSHOT_TOO_LARGE")
                self._snapshots[digest] = snapshot, dependencies
                self._size += size
            return snapshot.selector.copy()

    def _session_source(self, binding, selector):
        stored = self._snapshots.get(selector["digest"])
        _check(stored is not None and stored[0].selector == selector, "ACCESS_DENIED")
        self._validate_dependencies(binding, stored[1])
        return stored

    def read(self, selector, action, arguments, *, signal=None):
        control = signal or ReadControl()
        binding = None
        try:
            with self._grants._lock:
                binding = self._check_binding()
                _check(action in DATA_ACTIONS, "ACCESS_DENIED")
                _check(isinstance(selector, dict) and selector.keys() == SELECTOR_KEYS
                       and isinstance(arguments, dict) and not SELECTOR_KEYS & arguments.keys())
                generation = self._generation
                source, dependencies = self._session_source(binding, _selector(selector))
            control.check()
            arguments = _validate(action, selector | arguments)
            result = _envelope(getattr(source, action)(**arguments), selector)
            _check(len(_json(result)) <= MAX_REPLY, "ROW_TOO_LARGE" if action == "get" else "RESPONSE_TOO_LARGE")
            with self._grants._lock:
                self._validate_dependencies(self._check_generation(generation), dependencies)
                control.check()
                return result
        except MaterialError as error:
            if error.code == "ACCESS_DENIED":
                source_id = "session" if isinstance(selector, dict) and selector.get("sourceId") == "session" else None
                _deny(self._audit, "worker", uuid4().hex, binding, source_id, action)
            return _error(error.code)
        except Exception:
            return _error("BACKEND_UNAVAILABLE")
