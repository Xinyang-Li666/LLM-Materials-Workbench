"""Pool-only TiMem 1.0 bridge; no TiMem imports, adapter construction, or schema setup.

The trusted assembler supplies the native callables from a fresh isolated process and
one event loop. Configuration validation does not attest the actual peer or the pool
singleton state; the real lifecycle and server identity require scratch verification.
"""

import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum

from .evidence import KnowledgeError

_RESERVED_PORTS = {5432, 15432, 52177, 6333, 6334, 15980, 6379, 7474, 7687}
_POOL = {"pool_size": 1, "max_overflow": 0, "pool_timeout": 5, "pool_recycle": 300}


@dataclass(frozen=True, slots=True)
class ScratchPostgres:
    """Host-approved scratch declaration; values are not a live peer receipt."""

    run_id: str
    host: str
    port: int
    database: str
    role: str
    bootstrap_role: str
    credential_ref: str
    reserved_ports: frozenset[int]

    def redacted(self) -> dict[str, object]:
        return {
            "host": self.host,
            "port": self.port,
            "database": self.database,
            "role": self.role,
            "credential_ref": self.credential_ref,
            "backend": "postgresql",
            "runtime_verified": False,
        }

    def _validate(self) -> None:
        if not isinstance(self.run_id, str) or not re.fullmatch(r"[a-z0-9]{6,32}", self.run_id):
            raise KnowledgeError("INVALID_PARAMETER", "explicit scratch run ID required")
        prefix = f"knowledge_{self.run_id}"
        if (
            self.host != "127.0.0.1"
            or type(self.port) is not int
            or not 1024 <= self.port <= 65535
            or self.port in _RESERVED_PORTS
            or not isinstance(self.reserved_ports, frozenset)
            or any(type(port) is not int or not 1 <= port <= 65535 for port in self.reserved_ports)
            or self.port in self.reserved_ports
            or self.database != prefix
        ):
            raise KnowledgeError("ACCESS_DENIED", "explicit nonreserved scratch endpoint required")
        if self.role == self.bootstrap_role or any(
            not isinstance(role, str) or not re.fullmatch(rf"{prefix}_[a-z0-9_]{{1,20}}", role)
            for role in (self.role, self.bootstrap_role)
        ):
            raise KnowledgeError("ACCESS_DENIED", "distinct run-scoped PostgreSQL roles required")
        if not isinstance(self.credential_ref, str) or not re.fullmatch(
            r"credential:[a-zA-Z0-9][a-zA-Z0-9._/-]{0,127}", self.credential_ref
        ):
            raise KnowledgeError("INVALID_PARAMETER", "explicit credential reference required")


@dataclass(frozen=True, slots=True)
class TiMemSqlHooks:
    """Injected native seams; the freshness guard and config builder must do no I/O.

    Use the native POSTGRES enum member, legacy bootstrap/shutdown, and the unified
    manager's explicit initialize/cleanup. Do not use a get-or-auto-init helper.
    The process must be retired after use; this does not reset native globals.
    """

    postgres_type: Enum
    fresh_pools: Callable[[], bool]
    resolve_credential: Callable[[str], str]
    build_unified_config: Callable[..., object]
    bootstrap_legacy: Callable[[dict[str, object]], Awaitable[bool]]
    initialize_unified: Callable[[dict[Enum, object]], Awaitable[bool]]
    shutdown_legacy: Callable[[], Awaitable[None]]
    shutdown_unified: Callable[[], Awaitable[None]]


def _prepare(target: ScratchPostgres, hooks: TiMemSqlHooks) -> tuple[dict[str, object], object]:
    target._validate()
    if (
        not isinstance(hooks.postgres_type, Enum)
        or hooks.postgres_type.name != "POSTGRES"
        or hooks.postgres_type.value != "postgres"
        or not all(
            callable(callback)
            for callback in (
                hooks.fresh_pools,
                hooks.resolve_credential,
                hooks.build_unified_config,
                hooks.bootstrap_legacy,
                hooks.initialize_unified,
                hooks.shutdown_legacy,
                hooks.shutdown_unified,
            )
        )
    ):
        raise KnowledgeError("INVALID_PARAMETER", "explicit PostgreSQL native hooks required")
    try:
        fresh = hooks.fresh_pools() is True
    except Exception:
        fresh = False
    if not fresh:
        raise KnowledgeError("ACCESS_DENIED", "fresh isolated TiMem process required")
    try:
        password = hooks.resolve_credential(target.credential_ref)
    except Exception:
        password = None
    # Both installed pools interpolate the password into a URI without escaping it.
    if type(password) is not str or not re.fullmatch(r"[0-9a-fA-F]{64}", password):
        raise KnowledgeError("ACCESS_DENIED", "expected a disposable hex scratch credential")
    legacy = {
        "host": target.host,
        "port": target.port,
        "user": target.role,
        "database": target.database,
        "password": password,
        **_POOL,
    }
    unified_fields = {**legacy, "pool_pre_ping": True, "echo": False}
    try:
        unified = hooks.build_unified_config(pool_type=hooks.postgres_type, **unified_fields)
        conforms = getattr(unified, "pool_type", None) is hooks.postgres_type and all(
            type(actual := getattr(unified, key, None)) is type(expected) and actual == expected
            for key, expected in unified_fields.items()
        )
    except Exception:
        conforms = False
    if not conforms:
        raise KnowledgeError(
            "ACCESS_DENIED", "unified pool configuration mismatches scratch target"
        )
    return legacy, unified


async def _shutdown(stop: Callable[[], Awaitable[None]]) -> bool:
    try:
        return await stop() is None
    except Exception:
        return False


@asynccontextmanager
async def open_scratch_timem_sql(
    target: ScratchPostgres, hooks: TiMemSqlHooks
) -> AsyncIterator[dict[str, object]]:
    """Try both pools in native order; yield only a redacted declaration.

    Errors from native bootstrap/cleanup can contain DSNs and are not propagated.
    Cleanup covers each attempted pool, even one that reported failure after allocating.
    """
    legacy, unified = _prepare(target, hooks)
    unified_attempted = False
    try:
        try:
            legacy_ready = await hooks.bootstrap_legacy(legacy) is True
        except Exception:
            legacy_ready = False
        if not legacy_ready:
            raise KnowledgeError("EVIDENCE_UNAVAILABLE", "scratch legacy pool did not initialize")
        unified_attempted = True
        try:
            unified_ready = await hooks.initialize_unified({hooks.postgres_type: unified}) is True
        except Exception:
            unified_ready = False
        if not unified_ready:
            raise KnowledgeError("EVIDENCE_UNAVAILABLE", "scratch unified pool did not initialize")
        yield target.redacted()
    finally:
        unified_stopped = True
        try:
            if unified_attempted:
                unified_stopped = await _shutdown(hooks.shutdown_unified)
        finally:
            legacy_stopped = await _shutdown(hooks.shutdown_legacy)
        if not unified_stopped or not legacy_stopped:
            raise KnowledgeError(
                "RECONCILIATION_REQUIRED", "scratch pool cleanup not confirmed"
            ) from None
