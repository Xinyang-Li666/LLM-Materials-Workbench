"""Read-only workbench catalog and in-memory admission seam for a trusted Host.

Create a service per Host session. The Host supplies immutable binding/scope
objects, keeping their identity stable while the underlying grant is unchanged.
Readers must bind receipts to the actual enumeration, enforce their transport
deadline, and finish all pages. Revocation and version notifications enter this
boundary synchronously. The Host abandons in-flight transport work on these
notifications. Frozen runs use their own admission boundary.
"""

from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from secrets import token_bytes
from threading import Lock, RLock
from types import SimpleNamespace
from urllib.parse import urlsplit

from llm_materials import __version__ as LLM_MC_VERSION
from llm_materials.knowledge.scicrucible import CapabilitySnapshot
from llm_materials.knowledge.tool_context import ToolCard, build_tool_context

from .mcp import CallContext
from .mcp.server import McpServer

_CATEGORIES = {"capability": "mcp", "mcp": "mcp", "skill": "skill", "deposit": "deposit"}
_MODES = {"publicOnly", "versionAdapter", "off"}
_CONTROLS = {"off", "verified"}
_INTERNAL_VERSIONS = {
    "mcp": {"0.2.2-rc.5", "materials-mcp-list/1", "materials-first-release-list/1"},
    "skill": {"0.2.2-rc.5"},
    "capability": {"0.1.0"},
}
_FIELDS = ("inputSchema", "outputSchema", "invocationPolicy", "permission", "effects")
_SECTIONS = {"inputSchema", "outputSchema"}
_ID = re.compile(r"[\w.-]+(?:/[\w.-]+)?", re.UNICODE)
_SCHEMA_PROPERTY = re.compile(r"[\w.-]{1,150}", re.UNICODE)
_SHA256 = re.compile(r"[a-f0-9]{64}")
_SECRET = re.compile(
    r"credential|password|authorization:|api[-_ ]?key|bearer\s|access[-_ ]?token|secret",
    re.IGNORECASE,
)
_PATH = re.compile(r"[a-z]:[\\/]|\\\\|(?:^|\s|[\"'(])/(?!/)|https?://", re.IGNORECASE)
_MAX_REPLY = 65536
_MAX_SCHEMA = 1024 * 1024
_MAX_SOURCE_BYTES = 16 * 1024 * 1024
_MAX_SOURCE_ITEMS = 4096
_CURSOR_LIFETIME = timedelta(minutes=2)
_REASONS = {
    "identity": "身份未绑定",
    "service": "服务未接入",
    "deposit": "沉淀目录未接入",
    "denied": "来源访问已失效",
    "unknown": "枚举身份或完整性待验证",
    "failure": "目录读取失败 · 待验证",
    "incompatible": "目录适配不兼容 · 待验证",
    "off": "来源目录已关闭",
}


@dataclass(frozen=True, eq=False)
class HostBinding:
    subject: str
    session: object
    session_generation: int
    domain: str
    project_binding_version: int
    authorization_version: int
    expires_at: datetime


@dataclass(frozen=True, eq=False)
class CatalogScope:
    binding: HostBinding
    instance: object
    connection_generation: int
    implementation: str
    directory_version: str
    context: CallContext | None = None


@dataclass(frozen=True)
class ScopeFailure:
    """Authoritative negative source verification, without private diagnostics."""

    state: str


@dataclass(frozen=True)
class CatalogRead:
    scope: CatalogScope
    items: list[dict]
    complete: bool = True
    contract: str = "workbench-tools/1"
    context_hash: str | None = None


@dataclass(frozen=True)
class BoundCapabilitySnapshot:
    scope: CatalogScope
    project_id: str
    snapshot: CapabilitySnapshot


@dataclass(frozen=True, eq=False)
class Route:
    """Identity resolved from the live registration, with a name for Skill loads."""

    scope: CatalogScope
    stable_id: str
    version: str
    registered_identity: object
    skill_name: str | None = None
    optional: bool = True
    read_only: bool = True


@dataclass(frozen=True)
class AdmissionBridge:
    """Host evidence for the actual assembly and all applicable dispatch paths.

    The base policy check must be synchronous and side-effect-free. Candidate
    evaluation can wait, but must only evaluate both endpoints, without
    installing the candidate or invoking a tool. The two endpoints must use
    this service's single committed state at their actual boundaries.
    """

    scope: CatalogScope
    routes: tuple[Route, ...]
    base_allows: Callable[[Route], bool]
    evaluate_candidate: Callable[[Route, bool], tuple[bool, bool]]
    live_verified: bool = False


@dataclass(frozen=True)
class Provider:
    alias: str
    kind: str
    verify_scope: Callable[[], CatalogScope | ScopeFailure | None]
    public_reader: Callable[[CatalogScope], CatalogRead] | None = None
    private_reader: Callable[[CatalogScope], CatalogRead] | None = None
    catalog_mode: str = "publicOnly"
    session_control: str = "off"
    bridge: AdmissionBridge | None = None
    private: bool = False


class _CatalogProblem(Exception):
    def __init__(self, state, reason):
        self.state = state
        self.reason = reason


def _id(value):
    if not isinstance(value, str) or len(value) > 160 or not _ID.fullmatch(value):
        raise _CatalogProblem("incompatible", "incompatible")
    return value


def _text(value):
    if not isinstance(value, str):
        raise _CatalogProblem("incompatible", "incompatible")
    if len(value) > 500 or _SECRET.search(value) or _PATH.search(value):
        return None
    if any(ord(char) < 32 and char not in "\n\t" for char in value):
        return None
    return value


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _size(value):
    return len(_json(value).encode("utf-8"))


def _safe_reference(value):
    if not isinstance(value, str) or len(value) > 512 or _SECRET.search(value):
        return None
    if not _PATH.search(value):
        return value
    try:
        parsed = urlsplit(value)
        if (
            parsed.scheme == "https"
            and parsed.hostname
            and not (parsed.username or parsed.password or parsed.query)
        ):
            return value
    except ValueError:
        pass
    return None


def _schema(value, depth=0):
    """Project structural Schema keywords. No reference resolution or examples."""
    if type(value) is bool:
        return value
    if not isinstance(value, dict) or depth > 24:
        raise ValueError("unsupported schema")
    result = {}
    for key, item in value.items():
        if key in {"properties", "$defs", "definitions", "dependentSchemas"}:
            if not isinstance(item, dict):
                raise ValueError("invalid schema map")
            if any(
                not isinstance(name, str)
                or not _SCHEMA_PROPERTY.fullmatch(name)
                or _SECRET.search(name)
                for name in item
            ):
                raise ValueError("restricted schema map")
            result[key] = {name: _schema(child, depth + 1) for name, child in item.items()}
        elif key in {"allOf", "anyOf", "oneOf", "prefixItems"}:
            if not isinstance(item, list):
                raise ValueError("invalid subschemas")
            result[key] = [_schema(child, depth + 1) for child in item]
        elif key in {
            "not",
            "if",
            "then",
            "else",
            "items",
            "contains",
            "propertyNames",
            "additionalProperties",
            "unevaluatedProperties",
            "unevaluatedItems",
        }:
            result[key] = _schema(item, depth + 1)
        elif key in {"$ref", "$dynamicRef"}:
            ref = _safe_reference(item)
            if ref is None:
                raise ValueError("restricted schema reference")
            result[key] = ref
        elif key in {"required", "type", "enum", "const", "format"}:
            result[key] = _public_value(item, depth + 1)
        elif key in {
            "minItems",
            "maxItems",
            "minLength",
            "maxLength",
            "minProperties",
            "maxProperties",
            "minContains",
            "maxContains",
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "multipleOf",
            "uniqueItems",
        }:
            if type(item) not in (int, float, bool):
                raise ValueError("invalid schema constraint")
            result[key] = item
    if value and not result:
        raise ValueError("no publishable schema")
    return result


def _public_value(value, depth=0):
    if depth > 24:
        raise ValueError("metadata depth")
    if value is None or type(value) in (int, bool, float):
        return value
    if isinstance(value, str):
        result = _text(value)
        if result is not None:
            return result
    if isinstance(value, list):
        return [_public_value(child, depth + 1) for child in value]
    if isinstance(value, dict) and all(
        isinstance(key, str) and _SCHEMA_PROPERTY.fullmatch(key) and not _SECRET.search(key)
        for key in value
    ):
        return {key: _public_value(child, depth + 1) for key, child in value.items()}
    raise ValueError("restricted metadata")


def _field(row, key, source):
    value = row.get(key)
    if key in row.get("restricted", ()):
        return {"state": "restricted", "sourceRef": source}
    if key in row.get("confirmedEmpty", ()) and (
        value == [] or value == "none" or key in row and value is None
    ):
        return {"state": "confirmed_empty", "value": value, "sourceRef": source}
    if value is None:
        return {"state": "undeclared", "sourceRef": source}
    try:
        safe = _schema(value) if key in _SECTIONS else _public_value(value)
        if _size(safe) > (_MAX_SCHEMA if key in _SECTIONS else 2048):
            raise ValueError("metadata exceeds budget")
    except (ValueError, OverflowError, RecursionError):
        return {"state": "restricted", "sourceRef": source}
    return {"state": "declared", "value": safe, "sourceRef": source}


def read_mcp_catalog(server: McpServer, scope: CatalogScope) -> CatalogRead:
    """Enumerate the supported base server implementation with the verified context.

    The receiver exposes only the data required by that version of list_tools.
    The original server and its credential provider are never modified or called.
    Unrecognized implementations require their own identity-bound enumeration receipt.
    """
    server_type = McpServer
    if scope.implementation == "materials-first-release-list/1":
        from .mcp.first_release_lead import _READ_ROUTES
        from .mcp.real_bindings import _RealMcpServer

        server_type = _RealMcpServer
        if not isinstance(server, server_type) or any(
            name not in _READ_ROUTES or route[0].write for name, route in server.routes.items()
        ):
            raise _CatalogProblem("incompatible", "incompatible")
    elif scope.implementation != "materials-mcp-list/1":
        raise _CatalogProblem("incompatible", "incompatible")
    if type(server) is not server_type or scope.instance is not server:
        raise _CatalogProblem("incompatible", "incompatible")
    enumerate_tools = server_type.list_tools
    if getattr(server.list_tools, "__func__", None) is not enumerate_tools or tuple(
        inspect.signature(enumerate_tools).parameters
    ) != ("self",):
        raise _CatalogProblem("incompatible", "incompatible")
    context = scope.context
    if context is None:
        raise _CatalogProblem("unavailable", "unknown")
    calls = 0

    def enumeration_context():
        nonlocal calls
        calls += 1
        return context

    routes = dict(server.routes)
    receiver = SimpleNamespace(routes=routes, _context=enumeration_context)
    try:
        rows = enumerate_tools(receiver)
        if calls != 1 or not isinstance(rows, list):
            raise TypeError("invalid enumeration contract")
        items = [
            {
                **row,
                "permission": routes[row["name"]][0].scope,
                "write": routes[row["name"]][0].write,
            }
            for row in rows
        ]
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise _CatalogProblem("incompatible", "incompatible") from exc
    return CatalogRead(scope, items)


def read_capability_cards(
    scope: CatalogScope,
    *,
    topic: str,
    snapshot: BoundCapabilitySnapshot | None = None,
    structure_receipt: CatalogRead | None = None,
) -> CatalogRead:
    """Read the same-binding capability snapshot or already-issued discovery receipt."""
    if scope.implementation != "0.1.0" or scope.implementation != LLM_MC_VERSION:
        raise _CatalogProblem("incompatible", "incompatible")
    if topic == "evidence":
        if snapshot is None:
            raise _CatalogProblem("unbound", "service")
        if not isinstance(snapshot, BoundCapabilitySnapshot) or snapshot.scope is not scope:
            raise _CatalogProblem("unavailable", "unknown")
        if not isinstance(snapshot.snapshot, CapabilitySnapshot):
            raise _CatalogProblem("incompatible", "incompatible")
        context = build_tool_context(
            snapshot.project_id,
            capability_snapshot=snapshot.snapshot,
            research_context=None,
            evidence_only=True,
        )
        if context.schema_version != "llm-mc-tool-context/1.0":
            raise _CatalogProblem("incompatible", "incompatible")
        return CatalogRead(
            scope, [card.model_dump() for card in context.tools], context_hash=context.context_hash
        )
    if topic == "structure":
        if structure_receipt is None:
            raise _CatalogProblem("unbound", "service")
        if structure_receipt.scope is not scope or structure_receipt.complete is not True:
            raise _CatalogProblem("unavailable", "unknown")
        if structure_receipt.contract != "llm-mc-structure-discovery/1":
            raise _CatalogProblem("incompatible", "incompatible")
        return replace(structure_receipt, contract="workbench-tools/1")
    raise ValueError("topic must be evidence or structure")


def _normalize(kind, row):
    if not isinstance(row, dict) or type(row.get("hidden", False)) is not bool:
        raise _CatalogProblem("incompatible", "incompatible")
    if row.get("hidden"):
        return None
    if kind == "capability":
        try:
            card = ToolCard.model_validate(row)
        except ValueError as exc:
            raise _CatalogProblem("incompatible", "incompatible") from exc
        return {
            "id": _id(card.tool_id),
            "name": card.tool_id,
            "description": card.purpose,
            "permission": card.authorization,
            "effects": card.side_effect,
            "requiredInputs": list(card.required_inputs),
            "returns": card.returns,
            "declaredAvailability": card.availability,
        }
    row = dict(row)
    for key in ("restricted", "confirmedEmpty"):
        if key in row and (
            not isinstance(row[key], (list, tuple))
            or any(value not in _FIELDS for value in row[key])
        ):
            raise _CatalogProblem("incompatible", "incompatible")
    if kind == "deposit":
        status = row.get("status")
        if status in ("pending_review", "draft", "rejected", "retired", "revoked"):
            return None
        if status != "adopted":
            raise _CatalogProblem("incompatible", "incompatible")
        row["id"] = _id(row.get("id"))
        for key in ("version", "adoptionRef"):
            row[key] = _id(row.get(key))
        if "applicability" not in row:
            raise _CatalogProblem("incompatible", "incompatible")
        name = _text(row.get("name"))
        if name is None or not name.strip():
            return None
    else:
        row["id"] = _id(row.get("name"))
        if kind == "skill":
            invocation = row.get("invocation")
            if not isinstance(invocation, dict) or any(
                type(invocation.get(key)) is not bool for key in ("modelInvocable", "userInvocable")
            ):
                raise _CatalogProblem("incompatible", "incompatible")
            for key in ("source", "provider"):
                if not isinstance(row.get(key), str):
                    raise _CatalogProblem("incompatible", "incompatible")
            row["invocationPolicy"] = {
                key: invocation[key] for key in ("modelInvocable", "userInvocable")
            }
        elif not isinstance(row.get("inputSchema"), dict):
            raise _CatalogProblem("incompatible", "incompatible")
        if not isinstance(row.get("description"), str):
            raise _CatalogProblem("incompatible", "incompatible")
    return row


def _schema_sources(row, data):
    def without_duplicates(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate schema key")
        return result

    candidates = row.get("rawSchemas")
    if not isinstance(candidates, dict):
        return {}
    originals = {}
    for section in _SECTIONS:
        raw = candidates.get(section)
        field = data[section]
        if field["state"] != "declared" or not isinstance(raw, str):
            continue
        try:
            if len(raw.encode("utf-8")) > _MAX_SCHEMA:
                continue
            parsed = json.loads(raw, object_pairs_hook=without_duplicates)
            # Comparing serialized structures also distinguishes booleans from
            # numbers. Any dropped field requires a structured projection.
            if _json(parsed) == _json(field["value"]):
                originals[section] = raw
        except (ValueError, RecursionError):
            continue
    return originals


@dataclass(frozen=True)
class _Entry:
    key: str
    stable_id: str
    version: str
    data: dict
    route: Route | None
    schema_sources: dict[str, str]


@dataclass(frozen=True)
class _Slice:
    scope: CatalogScope | None
    status: dict
    entries: tuple[_Entry, ...] = ()


@dataclass
class _Source:
    config: Provider
    generation: int = 0
    request: int = 0
    result: _Slice | None = None
    disabled: set[Route] = field(default_factory=set)
    paused: bool = False
    control_failed: bool = False


def _error(code):
    status = {
        "ACCESS_DENIED": "denied",
        "CATALOG_CHANGED": "stale",
        "STALE_SESSION_STATE": "stale",
        "IDENTITY_UNAVAILABLE": "unavailable",
        "SESSION_CONTROL_UNAVAILABLE": "unavailable",
        "REPLY_TOO_LARGE": "unavailable",
    }.get(code, "invalid")
    return {"schema_version": 1, "status": status, "code": code}


class WorkbenchTools:
    """Per-session catalog projection and two-boundary admission state."""

    def __init__(self, providers, verify_session, *, clock=lambda: datetime.now(UTC)):
        self._sources = {}
        for config in providers:
            if (
                config.alias in self._sources
                or not _ID.fullmatch(config.alias)
                or _SECRET.search(config.alias)
                or config.kind not in _CATEGORIES
                or config.catalog_mode not in _MODES
                or config.session_control not in _CONTROLS
            ):
                raise ValueError("invalid provider configuration")
            self._sources[config.alias] = _Source(config)
        self._verify_session = verify_session
        self._clock = clock
        self._secret = token_bytes(32)
        self._lock = RLock()
        self._selections = Lock()
        self._binding = None
        self._revoked = False
        self._revision = 0
        self._session_revision = 0
        self._published_at = None

    def _opaque(self, *parts):
        return hmac.new(self._secret, _json(parts).encode(), hashlib.sha256).hexdigest()[:32]

    def _revision_key(self):
        return self._opaque("catalog", self._revision)

    def _invalidate(self, source):
        if source.disabled:
            source.paused = True
        source.disabled.clear()
        source.generation += 1
        source.result = None
        source.config = replace(source.config, bridge=None)
        self._revision += 1

    def invalidate_source(self, alias):
        """Host notification for a changed connection, grant, mapping or build."""
        with self._lock:
            self._invalidate(self._sources[alias])

    def revoke(self):
        """Immediately invalidate this session, including requests still in flight."""
        with self._lock:
            if not self._revoked:
                self._revoked = True
                for source in self._sources.values():
                    self._invalidate(source)

    def set_source_policy(self, alias, catalog_mode, *, session_control="off"):
        if catalog_mode not in _MODES or session_control not in _CONTROLS:
            raise ValueError("invalid source policy")
        with self._lock:
            source = self._sources[alias]
            config = source.config
            if (catalog_mode, session_control) != (config.catalog_mode, config.session_control):
                bridge = config.bridge if catalog_mode == config.catalog_mode else None
                self._invalidate(source)
                source.config = replace(
                    config,
                    catalog_mode=catalog_mode,
                    session_control=session_control,
                    bridge=bridge,
                )

    def set_admission_bridge(self, alias, bridge: AdmissionBridge):
        """Publish fresh, source-scoped Host verification after an integration change."""
        if not isinstance(bridge, AdmissionBridge) or bridge.live_verified is not True:
            raise ValueError("admission bridge needs live verification")
        with self._lock:
            source = self._sources[alias]
            if source.config.bridge is not bridge:
                self._invalidate(source)
                source.control_failed = False
                source.config = replace(source.config, bridge=bridge)

    def _session(self):
        with self._lock:
            if self._revoked:
                return None, "ACCESS_DENIED"
        try:
            binding = self._verify_session()
            if binding is not None and not isinstance(binding, HostBinding):
                raise TypeError("unexpected binding")
        except Exception:
            with self._lock:
                return None, "ACCESS_DENIED" if self._revoked else "IDENTITY_UNAVAILABLE"
        with self._lock:
            if self._revoked or (self._binding is not None and binding is not self._binding):
                self.revoke()
                return None, "ACCESS_DENIED"
            if binding is None:
                return None, "IDENTITY_UNBOUND"
            if not self._session_alive(binding):
                self.revoke()
                return None, "ACCESS_DENIED"
            self._binding = binding
        return binding, None

    def _session_alive(self, binding):
        try:
            return not self._revoked and binding.expires_at > self._clock()
        except (ValueError, TypeError):
            return False

    def _read_scope(self, config, binding):
        try:
            scope = config.verify_scope()
            if scope is None or isinstance(scope, ScopeFailure) and scope.state == "unbound":
                return None, ("unbound", "service")
            if isinstance(scope, ScopeFailure) and scope.state == "denied":
                return None, ("denied", "denied")
            if not isinstance(scope, CatalogScope):
                return None, ("unavailable", "unknown")
            if scope.binding is not binding or not self._scope_alive(scope):
                return None, ("denied", "denied")
            _id(scope.implementation)
            _id(scope.directory_version)
        except _CatalogProblem as exc:
            return None, (exc.state, exc.reason)
        except Exception:
            return None, ("unavailable", "failure")
        return scope, None

    def _scope_alive(self, scope):
        context = scope.context
        return self._session_alive(scope.binding) and (
            context is None
            or (
                isinstance(context, CallContext)
                and not context.revoked
                and context.expires_at > self._clock()
            )
        )

    def _status(self, config, state, reason, *, scope_key=None, count=None):
        if config.private and state != "ok":
            return {
                "category": _CATEGORIES[config.kind],
                "state": state,
                "reason": _REASONS[reason],
                "scopeKey": None,
                "observedAt": None,
                "verification": {"action": "list", "result": "pending"},
            }
        declaration = config.kind == "capability"
        status = {
            "providerId": config.alias,
            "category": _CATEGORIES[config.kind],
            "state": state,
            "reason": _REASONS.get(reason),
            "scopeKey": scope_key,
            "observedAt": self._clock().astimezone(UTC).isoformat().replace("+00:00", "Z"),
            "verification": {
                "action": "declaration" if declaration else "list",
                "result": ("declared" if declaration else "verified")
                if state == "ok"
                else "pending",
            },
        }
        if state == "ok" and not declaration:
            status["count"] = count
        return status

    def _reader(self, config, scope):
        if config.catalog_mode == "versionAdapter" and config.private_reader is not None:
            if scope.implementation not in _INTERNAL_VERSIONS.get(config.kind, ()):
                raise _CatalogProblem("incompatible", "incompatible")
            return config.private_reader
        if config.public_reader is None:
            reason = "deposit" if config.kind == "deposit" else "service"
            raise _CatalogProblem("unbound", reason)
        return config.public_reader

    def _entry(self, config, scope, scope_key, row, context_hash):
        stable_id = row["id"]
        version = _id(row.get("version", scope.directory_version))
        reference = _id(scope.directory_version)
        data = {
            "category": _CATEGORIES[config.kind],
            "displayName": row["name"],
            "provider": config.alias,
            "scopeKey": scope_key,
            "version": version,
            "originRef": row.get("adoptionRef", reference),
            "description": _text(row.get("description", "")),
            **{key: _field(row, key, reference) for key in _FIELDS},
        }
        data["availability"] = "pending"
        data["reason"] = "映射或运行就绪待验证"
        if config.kind == "deposit":
            data["availability"] = "template_readable"
            data["reason"] = None
            data["applicability"] = _field(
                {"applicability": row["applicability"]}, "applicability", reference
            ).get("value")
        elif config.kind == "skill":
            data["skillSource"] = _text(row["source"])
            data["skillProvider"] = _text(row["provider"])
        elif config.kind == "capability":
            data["declaredAvailability"] = row["declaredAvailability"]
            data["requiredInputs"] = _public_value(row["requiredInputs"])
            data["returns"] = _text(row["returns"])
            data["contextHash"] = context_hash
            data["reason"] = "候选能力声明"
        bridge = config.bridge
        route = None
        if (
            config.kind != "capability"
            and row.get("write") is not True
            and bridge is not None
            and bridge.live_verified is True
            and bridge.scope is scope
        ):
            name = row["name"] if config.kind == "skill" else None
            matches = [
                candidate
                for candidate in bridge.routes
                if candidate.scope is scope
                and candidate.stable_id == stable_id
                and candidate.version == version
                and candidate.skill_name == name
                and candidate.registered_identity is not None
            ]
            if len(matches) > 1:
                raise _CatalogProblem("incompatible", "incompatible")
            if matches and (name is None or row["invocationPolicy"]["modelInvocable"]):
                data["availability"] = "available"
                data["reason"] = None
                candidate = matches[0]
                if candidate.optional is True and candidate.read_only is True:
                    route = candidate
        key = self._opaque("tool", scope_key, config.kind, stable_id, version)
        return _Entry(key, stable_id, version, data, route, _schema_sources(row, data))

    def _enumerate(self, config, scope, scope_key):
        try:
            result = self._reader(config, scope)(scope)
            if (
                not isinstance(result, CatalogRead)
                or result.scope is not scope
                or result.complete is not True
            ):
                raise _CatalogProblem("unavailable", "unknown")
            if (
                result.contract != "workbench-tools/1"
                or not isinstance(result.items, list)
                or result.context_hash is not None
                and (
                    not isinstance(result.context_hash, str)
                    or not _SHA256.fullmatch(result.context_hash)
                )
            ):
                raise _CatalogProblem("incompatible", "incompatible")
            if len(result.items) > _MAX_SOURCE_ITEMS:
                raise _CatalogProblem("unavailable", "failure")
            entries = []
            seen = set()
            budget = _MAX_SOURCE_BYTES
            for raw in result.items:
                row = _normalize(config.kind, raw)
                if row is None:
                    continue
                entry = self._entry(config, scope, scope_key, row, result.context_hash)
                if entry.key in seen:
                    raise _CatalogProblem("incompatible", "incompatible")
                budget -= _size(entry.data) + _size(entry.schema_sources)
                if budget < 0:
                    raise _CatalogProblem("unavailable", "failure")
                seen.add(entry.key)
                entries.append(entry)
            entries.sort(key=lambda entry: (entry.stable_id, entry.version))
            return _Slice(
                scope,
                self._status(config, "ok", None, scope_key=scope_key, count=len(entries)),
                tuple(entries),
            )
        except _CatalogProblem as exc:
            return _Slice(scope, self._status(config, exc.state, exc.reason))
        except Exception:
            return _Slice(scope, self._status(config, "unavailable", "failure"))

    def _refresh(self, source, binding):
        with self._lock:
            config = source.config
            source.request += 1
            request = source.request
            generation = source.generation
            old_scope = source.result.scope if source.result else None
        scope = None
        if config.catalog_mode == "off":
            result = _Slice(None, self._status(config, "unbound", "off"))
        else:
            scope, failure = self._read_scope(config, binding)
            if failure:
                state, reason = failure
                if reason == "service" and config.kind == "deposit":
                    reason = "deposit"
                result = _Slice(None, self._status(config, state, reason))
            else:
                key = self._opaque("scope", config.alias, generation, id(scope))
                result = self._enumerate(config, scope, key)
                rechecked, problem = self._read_scope(config, binding)
                if rechecked is not scope:
                    state, reason = problem or ("unavailable", "unknown")
                    result = _Slice(None, self._status(config, state, reason))
        checked_binding, error = self._session()
        with self._lock:
            if checked_binding is not binding or not self._session_alive(binding):
                return error or "ACCESS_DENIED"
            if source.request != request or source.generation != generation:
                return "CATALOG_CHANGED"
            if result.scope is not None and not self._scope_alive(result.scope):
                result = _Slice(None, self._status(config, "denied", "denied"))
            if old_scope is not None and (
                old_scope is not result.scope or result.status["state"] != "ok"
            ):
                self._invalidate(source)
            source.result = result
            self._published_at = self._clock()
            self._revision += 1
        return None

    def _check_catalog(self, binding, revision):
        """Recheck each scope before reusing a cached catalog or committing selection."""
        with self._lock:
            observed = [
                (source, source.config, source.result)
                for source in self._sources.values()
                if source.result is not None and source.result.scope is not None
            ]
        changed = []
        for source, config, result in observed:
            scope, failure = self._read_scope(config, binding)
            if scope is not result.scope:
                changed.append((source, result, failure))
        checked, error = self._session()
        with self._lock:
            if checked is not binding or not self._session_alive(binding):
                return error or "ACCESS_DENIED"
            for source, result, failure in changed:
                if source.result is result:
                    self._invalidate(source)
                    state, reason = failure or ("unavailable", "unknown")
                    source.result = _Slice(None, self._status(source.config, state, reason))
            if any(failure and failure[0] == "denied" for _, _, failure in changed):
                return "ACCESS_DENIED"
            if revision != self._revision_key():
                return "CATALOG_CHANGED"
        return None

    def _final(self, binding, revision):
        if binding is not self._binding or not self._session_alive(binding):
            return "ACCESS_DENIED"
        for source in self._sources.values():
            result = source.result
            if (
                result is not None
                and result.scope is not None
                and not self._scope_alive(result.scope)
            ):
                self._invalidate(source)
                return "ACCESS_DENIED"
        if revision != self._revision_key():
            return "CATALOG_CHANGED"
        return None

    def _base_allows(self, source, route):
        bridge = source.config.bridge
        try:
            return bridge.base_allows(route) is True
        except Exception:
            return False

    def _controllable(self, source, entry):
        return (
            entry.route is not None
            and source.config.session_control == "verified"
            and not source.paused
            and not source.control_failed
            and self._base_allows(source, entry.route)
        )

    def _summary(self, value):
        if "value" in value and _size(value["value"]) > 800:
            return {key: item for key, item in value.items() if key != "value"}
        return value

    def _list_item(self, source, entry):
        data = entry.data
        controllable = self._controllable(source, entry)
        return {
            **{
                key: data[key]
                for key in (
                    "category",
                    "displayName",
                    "provider",
                    "version",
                    "scopeKey",
                    "availability",
                    "reason",
                )
            },
            "toolKey": entry.key,
            "verification": source.result.status["verification"],
            "inputSummary": self._summary(data["inputSchema"]),
            "outputSummary": self._summary(data["outputSchema"]),
            "permission": data["permission"],
            "effects": data["effects"],
            "control": {
                "controllable": controllable,
                "reason": None if controllable else "会话控制未接入",
                "policyRef": "host-admission/1" if controllable else None,
            },
            "effectiveEnabled": (entry.route not in source.disabled) if controllable else None,
        }

    def _cursor(self, context, offset):
        return f"{offset}.{self._opaque('page', context, offset)}"

    def _cursor_expired(self):
        return self._published_at is None or self._clock() >= self._published_at + _CURSOR_LIFETIME

    def _offset(self, context, cursor):
        if cursor is None:
            return 0
        if not isinstance(cursor, str) or not re.fullmatch(
            r"[1-9][0-9]{0,7}\.[a-f0-9]{32}", cursor
        ):
            return None
        offset = int(cursor.split(".")[0])
        return offset if hmac.compare_digest(self._cursor(context, offset), cursor) else None

    def _catalog_status(self, statuses):
        states = {status["state"] for status in statuses}
        if "ok" in states:
            return "ok" if len(states) == 1 else "partial"
        if states <= {"unbound"}:
            return "unbound"
        if states <= {"denied", "unbound"}:
            return "denied"
        return "unavailable"

    def _page(self, category, cursor, revision):
        statuses, rows = [], []
        ordered = sorted(
            self._sources.values(),
            key=lambda source: (_CATEGORIES[source.config.kind], source.config.alias),
        )
        for source in ordered:
            if category != "all" and _CATEGORIES[source.config.kind] != category:
                continue
            result = source.result
            if result is None:
                reason = "deposit" if source.config.kind == "deposit" else "service"
                statuses.append(self._status(source.config, "unbound", reason))
            else:
                statuses.append(result.status)
                rows.extend((source, item) for item in result.entries)
        statuses = [
            value
            for index, value in enumerate(statuses)
            if "providerId" in value or value not in statuses[:index]
        ]
        status = self._catalog_status(statuses)
        if status == "denied":
            return _error("ACCESS_DENIED")
        context = ("list", revision, category)
        offset = self._offset(context, cursor)
        if offset is None or cursor is not None and (self._cursor_expired() or offset >= len(rows)):
            return _error("CATALOG_CHANGED")
        reply = {
            "schema_version": 1,
            "status": status,
            "revision": revision,
            "sessionRevision": self._session_revision,
            "providers": statuses,
            "items": [],
            "nextCursor": None,
            "pendingRealDevice": True,
        }
        for source, entry in rows[offset : offset + 30]:
            reply["items"].append(self._list_item(source, entry))
        while reply["items"]:
            end = offset + len(reply["items"])
            reply["nextCursor"] = self._cursor(context, end) if end < len(rows) else None
            if _size(reply) <= _MAX_REPLY:
                return reply
            reply["items"].pop()
        if offset < len(rows):
            return _error("REPLY_TOO_LARGE")
        return reply if _size(reply) <= _MAX_REPLY else _error("REPLY_TOO_LARGE")

    def list_catalog(self, *, category="all", provider=None, cursor=None, revision=None):
        if (
            category not in ("all", "mcp", "skill", "deposit")
            or cursor is not None
            and (not isinstance(revision, str) or provider is not None)
        ):
            return _error("INVALID_PARAMETER")
        binding, error = self._session()
        if error == "IDENTITY_UNBOUND":
            return {
                "schema_version": 1,
                "status": "unbound",
                "revision": None,
                "sessionRevision": 0,
                "items": [],
                "nextCursor": None,
                "pendingRealDevice": True,
                "providers": [
                    self._status(source.config, "unbound", "identity")
                    for source in self._sources.values()
                    if category == "all" or _CATEGORIES[source.config.kind] == category
                ],
            }
        if error:
            return _error(error)
        if cursor is None:
            if provider is not None and (
                not isinstance(provider, str) or provider not in self._sources
            ):
                return _error("ACCESS_DENIED")
            if provider is not None:
                source = self._sources[provider]
                with self._lock:
                    if source.config.private and (
                        source.result is None or source.result.status["state"] != "ok"
                    ):
                        return _error("ACCESS_DENIED")
                targets = (source,)
            else:
                targets = self._sources.values()
            for source in targets:
                selected_category = category == "all" or _CATEGORIES[source.config.kind] == category
                if selected_category and (error := self._refresh(source, binding)):
                    return _error(error)
            with self._lock:
                revision = self._revision_key()
        if error := self._check_catalog(binding, revision):
            return _error(error)
        with self._lock:
            if error := self._final(binding, revision):
                return _error(error)
            reply = self._page(category, cursor, revision)
            return (
                _error(error)
                if (error := self._final(binding, revision))
                else json.loads(_json(reply))
            )

    def _find(self, key):
        for source in self._sources.values():
            if source.result is not None:
                for entry in source.result.entries:
                    if entry.key == key:
                        return source, entry
        return None, None

    def _section_page(self, entry, revision, section, cursor):
        field = entry.data[section]
        if "value" not in field or field["state"] != "declared":
            if cursor is not None:
                raise _CatalogProblem("stale", "CATALOG_CHANGED")
            return None
        original = entry.schema_sources.get(section)
        representation = "projection" if original is None else "source"
        serialized = (original if original is not None else _json(field["value"])).encode("utf-8")
        sha = hashlib.sha256(serialized).hexdigest()
        context = ("schema", revision, entry.key, section, sha)
        offset = self._offset(context, cursor)
        if (
            offset is None
            or offset >= len(serialized)
            or cursor is not None
            and self._cursor_expired()
        ):
            raise _CatalogProblem("stale", "CATALOG_CHANGED")
        text = serialized[offset : offset + 12000].decode("utf-8", errors="ignore")
        end = offset + len(text.encode("utf-8"))
        return {
            "section": section,
            "representation": representation,
            "sha256": sha,
            "offset": offset,
            "endOffset": end,
            "totalBytes": len(serialized),
            "text": text,
            "nextCursor": self._cursor(context, end) if end < len(serialized) else None,
        }

    def describe_tool(self, tool_key, revision, *, section=None, cursor=None):
        if (
            section not in (None, "inputSchema", "outputSchema")
            or cursor is not None
            and section is None
        ):
            return _error("INVALID_PARAMETER")
        binding, error = self._session()
        if error:
            return _error("ACCESS_DENIED" if error == "IDENTITY_UNBOUND" else error)
        if error := self._check_catalog(binding, revision):
            return _error(error)
        with self._lock:
            if error := self._final(binding, revision):
                return _error(error)
            source, entry = self._find(tool_key)
            if entry is None:
                return _error("ACCESS_DENIED")
            data = entry.data
            reply = {
                **data,
                "schema_version": 1,
                "status": "ok",
                "toolKey": entry.key,
                "revision": revision,
                "observedAt": source.result.status["observedAt"],
                "inputSchema": self._summary(data["inputSchema"]),
                "outputSchema": self._summary(data["outputSchema"]),
                "sideEffects": data["effects"],
                "permissionSource": data["permission"]["sourceRef"],
                "sectionPage": None,
            }
            reply.pop("effects")
            if entry.route is not None:
                reply["hostPolicy"] = {
                    "sourceRef": "host-admission/1",
                    "baseAllows": self._base_allows(source, entry.route),
                    "readOnly": True,
                }
            if section is not None:
                try:
                    reply["sectionPage"] = self._section_page(entry, revision, section, cursor)
                except _CatalogProblem as exc:
                    return _error(exc.reason)
            if error := self._final(binding, revision):
                return _error(error)
            return (
                json.loads(_json(reply))
                if _size(reply) <= _MAX_REPLY
                else _error("REPLY_TOO_LARGE")
            )

    def set_session_tool_enabled(self, tool_key, enabled, revision, expected_session_revision):
        if (
            type(enabled) is not bool
            or type(expected_session_revision) is not int
            or expected_session_revision < 0
        ):
            return _error("INVALID_PARAMETER")
        with self._selections:
            binding, error = self._session()
            if error:
                return _error("ACCESS_DENIED" if error == "IDENTITY_UNBOUND" else error)
            if error := self._check_catalog(binding, revision):
                return _error(error)
            with self._lock:
                if error := self._final(binding, revision):
                    return _error(error)
                source, entry = self._find(tool_key)
                if entry is None:
                    return _error("ACCESS_DENIED")
                route = entry.route
                if route is not None and not self._base_allows(source, route):
                    return _error("ACCESS_DENIED")
                if not self._controllable(source, entry):
                    return _error("SESSION_CONTROL_UNAVAILABLE")
                if error := self._final(binding, revision):
                    return _error(error)
                current = route not in source.disabled
                if current != enabled and expected_session_revision != self._session_revision:
                    return _error("STALE_SESSION_STATE")
                if expected_session_revision > self._session_revision:
                    return _error("STALE_SESSION_STATE")
                bridge = source.config.bridge

            # Candidate readback can block. The committed mask stays unchanged
            # and revocation/version notifications never wait on this queue.
            try:
                assembled, dispatched = bridge.evaluate_candidate(route, enabled)
                proven = assembled is enabled and dispatched is enabled
            except Exception:
                proven = False

            if error := self._check_catalog(binding, revision):
                return _error(error)
            with self._lock:
                allowed = self._base_allows(source, route)
                if error := self._final(binding, revision):
                    return _error(error)
                if not allowed:
                    return _error("ACCESS_DENIED")
                if not proven:
                    source.control_failed = True
                    if source.disabled:
                        source.paused = True
                    self._revision += 1
                    return _error("SESSION_CONTROL_UNAVAILABLE")
                if current != enabled:
                    if enabled:
                        source.disabled.discard(route)
                    else:
                        source.disabled.add(route)
                    self._session_revision += 1
                return {
                    "schema_version": 1,
                    "status": "ok",
                    "toolKey": tool_key,
                    "revision": revision,
                    "sessionRevision": self._session_revision,
                    "effectiveEnabled": enabled,
                }

    def _admit(self, routes, deliver):
        binding, error = self._session()
        if error:
            return deliver(())
        requested = set(routes)
        with self._lock:
            matches = {
                entry.route: (source, source.config, source.result)
                for source in self._sources.values()
                if source.result is not None and not source.paused
                for entry in source.result.entries
                if entry.route in requested and entry.route not in source.disabled
            }
        valid = {}
        for route, (source, config, result) in matches.items():
            scope, _ = self._read_scope(config, binding)
            if scope is route.scope:
                valid[route] = (source, result)
            else:
                with self._lock:
                    if source.result is result:
                        self._invalidate(source)
        checked, _ = self._session()
        with self._lock:
            if checked is not binding or not self._session_alive(binding):
                return deliver(())
            admitted = []
            for route in routes:
                if route not in valid:
                    continue
                source, result = valid[route]
                if (
                    self._base_allows(source, route)
                    and source.result is result
                    and not source.paused
                    and route not in source.disabled
                    and self._scope_alive(route.scope)
                ):
                    admitted.append(route)
            # Holding the same lock as revoke and invalidate keeps the final
            # check and synchronous handoff in one critical section.
            return deliver(tuple(admitted) if self._session_alive(binding) else ())

    def next_round(self, routes):
        """Filter Host-resolved optional routes for the next dialogue turn."""
        return self._admit(tuple(routes), lambda routes: routes)

    def dispatch(self, route, handoff, *, registered_identity, skill_name=None):
        """Hand off by actual registration identity and exact Skill loader name.

        Handoff must only accept the call synchronously (e.g. enqueue it). Any
        subsequent execution runs outside this boundary. Direct, indirect and
        by-name calls must use the same check in the Host.
        """
        if (
            not isinstance(route, Route)
            or route.registered_identity is not registered_identity
            or route.skill_name != skill_name
        ):
            return _error("ACCESS_DENIED")
        return self._admit(
            (route,), lambda routes: handoff() if routes else _error("ACCESS_DENIED")
        )
