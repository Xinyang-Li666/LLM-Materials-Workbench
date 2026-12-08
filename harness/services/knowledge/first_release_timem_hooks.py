"""Bind the reviewed TiMem 1.0 pool shape without loading TiMem or starting pools.

Pass module objects from a clean, dedicated process; file paths are a lexical
provenance check, not proof of packaging or filesystem isolation. Native startup
and shutdown can log DSN-bearing exceptions and can hide disposal failures. The
launcher must contain vendor logs, verify live resources, and retire the process.
"""

from collections.abc import Callable
from enum import Enum
from inspect import iscoroutinefunction, signature
from pathlib import Path
from types import ModuleType

from .evidence import KnowledgeError
from .first_release_timem_sql import TiMemSqlHooks

_MISSING = object()


def _source(module: ModuleType, root: Path, name: str) -> dict:
    if isinstance(module, ModuleType) and module.__name__ == name:
        namespace = vars(module)
        location = namespace.get("__file__")
        if isinstance(location, str) and Path(location) == root.joinpath(
            *name.split(".")
        ).with_suffix(".py"):
            return namespace
    raise KnowledgeError("ACCESS_DENIED", "native TiMem source is outside the approved package")


def _monitor_stopped(instance: object) -> bool:
    task = getattr(instance, "_monitoring_task", _MISSING)
    return task is None or (callable(getattr(task, "done", None)) and task.done() is True)


def _shape(legacy: dict, bootstrap: dict, unified: dict) -> tuple:
    try:
        legacy_type = legacy["ConnectionPoolManager"]
        bootstrap_type = bootstrap["ConnectionPoolBootstrap"]
        unified_type = unified["UnifiedConnectionManager"]
        postgres = unified["ConnectionPoolType"].POSTGRES
        build = unified["ConnectionPoolConfig"]
        legacy_boot = bootstrap["bootstrap_connection_pool"]
        legacy_stop = legacy["shutdown_connection_pool"]
        if not all(
            isinstance(cls, type) for cls in (legacy_type, bootstrap_type, unified_type, build)
        ):
            raise TypeError
        if (
            not isinstance(postgres, Enum)
            or postgres.name != "POSTGRES"
            or postgres.value != "postgres"
        ):
            raise TypeError
        # The bootstrap module must close over the same legacy singleton module.
        for imported in ("initialize_connection_pool", "get_connection_pool_manager"):
            if not callable(legacy[imported]) or bootstrap[imported] is not legacy[imported]:
                raise TypeError
        for call, args, kwargs in (
            (legacy_boot, (), {"config": {}}),
            (legacy_stop, (), {}),
            (unified_type.initialize, (None,), {"configs": {}}),
            (unified_type.cleanup_all_pools, (None,), {}),
        ):
            if not iscoroutinefunction(call):
                raise TypeError
            signature(call).bind(*args, **kwargs)
        signature(unified_type).bind()
        signature(build).bind(
            **dict.fromkeys(
                (
                    "pool_type",
                    "host",
                    "port",
                    "user",
                    "password",
                    "database",
                    "pool_size",
                    "max_overflow",
                    "pool_timeout",
                    "pool_recycle",
                    "pool_pre_ping",
                    "echo",
                )
            )
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        raise KnowledgeError("INVALID_PARAMETER", "incompatible native TiMem pool API") from None
    return legacy_type, bootstrap_type, unified_type, postgres, build, legacy_boot, legacy_stop


def bind_native_timem_sql(
    *,
    clean_package_root: Path,
    legacy_module: ModuleType,
    bootstrap_module: ModuleType,
    unified_module: ModuleType,
    resolve_credential: Callable[[str], str],
    vendor_logs_contained: bool,
) -> TiMemSqlHooks:
    """Accept explicit sources only; return a one-use bridge for one event loop.

    Never call the module's unified get-or-auto-init helper. Its cleanup helper
    also cannot see a directly initialized class instance until its alias is set.
    """
    if (
        not isinstance(clean_package_root, Path)
        or not clean_package_root.is_absolute()
        or ".." in clean_package_root.parts
        or clean_package_root == clean_package_root.parent
        or ".runtime" in {part.casefold() for part in clean_package_root.parts}
        or vendor_logs_contained is not True
        or not callable(resolve_credential)
    ):
        raise KnowledgeError(
            "ACCESS_DENIED", "explicit clean package and contained vendor logs required"
        )
    legacy = _source(legacy_module, clean_package_root, "storage.connection_pool_manager")
    bootstrap = _source(
        bootstrap_module, clean_package_root, "timem.core.connection_pool_bootstrap"
    )
    unified = _source(unified_module, clean_package_root, "timem.core.unified_connection_manager")
    legacy_type, bootstrap_type, unified_type, postgres, build, legacy_boot, legacy_stop = _shape(
        legacy, bootstrap, unified
    )
    admitted = False
    legacy_attempted = False
    legacy_ready = False
    owned_legacy = None
    owned_unified = None

    def legacy_cold() -> bool:
        return (
            legacy.get("_connection_pool_manager", _MISSING) is None
            and vars(legacy_type).get("_instance", _MISSING) is None
            and vars(bootstrap_type).get("_initialized", _MISSING) is False
        )

    def unified_cold() -> bool:
        return (
            unified.get("_unified_connection_manager", _MISSING) is None
            and vars(unified_type).get("_instance", _MISSING) is None
            and vars(unified_type).get("_initialized", _MISSING) is False
        )

    def fresh_pools() -> bool:
        nonlocal admitted
        if admitted or not legacy_cold() or not unified_cold():
            return False
        admitted = True
        return True

    async def bootstrap_legacy(config: dict[str, object]) -> bool:
        nonlocal legacy_attempted, legacy_ready, owned_legacy
        if (
            not admitted
            or legacy_attempted
            or not legacy_cold()
            or not unified_cold()
            or not config
        ):
            return False
        legacy_attempted = True
        try:
            native_ready = await legacy_boot(config=config) is True
        except Exception:
            native_ready = False
        finally:
            owned_legacy = vars(legacy_type).get("_instance", _MISSING)
        legacy_ready = (
            native_ready
            and isinstance(owned_legacy, legacy_type)
            and legacy.get("_connection_pool_manager") is owned_legacy
            and vars(bootstrap_type).get("_initialized") is True
            and getattr(owned_legacy, "_engine", None) is not None
            and getattr(owned_legacy, "_session_factory", None) is not None
        )
        return legacy_ready

    async def initialize_unified(configs: dict[Enum, object]) -> bool:
        nonlocal owned_unified
        if (
            not legacy_ready
            or owned_unified is not None
            or not unified_cold()
            or set(configs) != {postgres}
        ):
            return False
        try:
            owned_unified = unified_type()
            ready = await owned_unified.initialize(configs=configs) is True
        except Exception:
            return False
        return (
            ready
            and vars(unified_type).get("_instance") is owned_unified
            and getattr(owned_unified, "_initialized", None) is True
            and all(
                isinstance(entries := getattr(owned_unified, name, None), dict)
                and set(entries) == {postgres}
                and entries[postgres] is not None
                for name in ("_engines", "_session_factories", "_configs")
            )
            and owned_unified._configs[postgres] is configs[postgres]
        )

    async def shutdown_legacy() -> None:
        if not legacy_attempted:
            return
        alias = legacy.get("_connection_pool_manager", _MISSING)
        if (alias is not None and alias is not owned_legacy) or vars(legacy_type).get(
            "_instance", _MISSING
        ) is not owned_legacy:
            raise KnowledgeError("RECONCILIATION_REQUIRED", "legacy pool ownership changed")
        await legacy_stop()
        if legacy.get("_connection_pool_manager", _MISSING) is not None or (
            owned_legacy is not None
            and (
                getattr(owned_legacy, "_engine", _MISSING) is not None
                or getattr(owned_legacy, "_session_factory", _MISSING) is not None
                or getattr(owned_legacy, "_is_monitoring", _MISSING) is not False
                or not _monitor_stopped(owned_legacy)
            )
        ):
            raise KnowledgeError("RECONCILIATION_REQUIRED", "legacy pool state did not clear")

    async def shutdown_unified() -> None:
        if owned_unified is None:
            return
        alias = unified.get("_unified_connection_manager", _MISSING)
        if (alias is not None and alias is not owned_unified) or vars(unified_type).get(
            "_instance", _MISSING
        ) is not owned_unified:
            raise KnowledgeError("RECONCILIATION_REQUIRED", "unified pool ownership changed")
        await owned_unified.cleanup_all_pools()
        if (
            getattr(owned_unified, "_initialized", _MISSING) is not False
            or not _monitor_stopped(owned_unified)
            or any(
                not isinstance(state := getattr(owned_unified, name, None), dict) or state
                for name in ("_engines", "_session_factories", "_configs", "_stats")
            )
        ):
            raise KnowledgeError("RECONCILIATION_REQUIRED", "unified pool state did not clear")

    return TiMemSqlHooks(
        postgres_type=postgres,
        fresh_pools=fresh_pools,
        resolve_credential=resolve_credential,
        build_unified_config=build,
        bootstrap_legacy=bootstrap_legacy,
        initialize_unified=initialize_unified,
        shutdown_legacy=shutdown_legacy,
        shutdown_unified=shutdown_unified,
    )
