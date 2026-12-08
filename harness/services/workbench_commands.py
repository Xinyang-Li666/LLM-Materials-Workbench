"""Local worker for the DSH P1 command service. Configuration is Host-owned."""

from __future__ import annotations

import asyncio
import json
import re
import runpy
import sys
from contextlib import ExitStack, nullcontext
from pathlib import Path
from time import monotonic
from uuid import uuid4

from llm_materials.storage.event_store import EventStore, EventStoreRevisionConflict
from llm_materials.storage.index import SCICRUCIBLE_CREDENTIAL_PREFIX
from llm_materials.storage.layout import PROJECT_ID, StorageLayout
from llm_materials.workflow.service import WorkflowService
from llm_materials.workflow.states import WorkflowPhase, fold_events

from .formal_read_registry import FORMAL_BINDING, FormalReadRegistry
from .knowledge.workbench_context import render_context
from .knowledge.workbench_memory import WorkbenchMemory, worker_frame
from .knowledge.workbench_review import MemoryReview
from .mcp import Rejection, receipt, scoped_path
from .mcp.workbench_queries import (
    COUNTERS as COUNTERS,
    EVIDENCE_QUERY as EVIDENCE_QUERY,
    PROJECT_READ,
    WorkbenchReads,
    evidence_summary as _evidence_summary,
    read_page,
    unavailable as unavailable,
    validate_status as _validate_status,
)
from .mcp.workbench_read import SECTIONS, SOURCES, describe_snapshot, open_workbench_read

FORMAL_MEMORY_READS = ("overview", "browse", "detail", "search", "review")


def migration_audit(options: dict, given: str) -> dict:
    """Reuse the pilot inventory and hash routines against its reconciled ledger."""
    script = Path(options["script"]).resolve(strict=True)
    pilot = runpy.run_path(str(script))
    source, target = pilot["SOURCE"], pilot["TARGET"]
    if script != target / "migrate-boride.py" or Path(given).resolve() != source:
        raise Rejection("ACCESS_DENIED", "migration:source")
    receipt_path = scoped_path(target / "migration-receipt.reconciled.json", target)
    receipt = json.loads(receipt_path.read_bytes())
    ledger_path = scoped_path(target / receipt["reconciled_artifacts"] / "migration-state.json", target)
    ledger = json.loads(ledger_path.read_bytes())
    if ledger["migration_batch_id"] != receipt["migration_batch_id"]:
        raise ValueError("Migration ledger differs from receipt")
    observed, _, failures, _ = pilot["snapshot"]()
    inventory = {row["rel_path"]: row for row in observed}
    expected_paths = set()
    differences = 0
    indexed_targets = []
    for row in ledger["files"]:
        original = row["rel_path"]
        current = inventory.get(original)
        expected_paths.add(original)
        if current is None or current["sha256"] != row["sha256"] or current["size"] != row["size"]:
            differences += 1
        if "target_rel_path" not in row:
            if row["disposition"] != "legacy_execution_reference":
                differences += 1
            continue
        name = row["target_rel_path"]
        path = pilot["destination"](name)
        try:
            digest = pilot["file_hash"](path)
            size = path.stat().st_size
        except (FileNotFoundError, IsADirectoryError):
            differences += 1
            continue
        indexed_targets.append({"rel_path": name, "size": size, "sha256": digest})
        expected = row["sha256"] if row["disposition"] == "byte_copy" else row["expected_target_sha256"]
        differences += digest != expected
    new_failures = len(failures.keys() - receipt["source_enumeration_failures"].keys())
    differences += len(inventory.keys() - expected_paths) + new_failures
    target_hash = pilot["sha"](pilot["json_bytes"](sorted(indexed_targets, key=lambda row: row["rel_path"])))
    source_hash = pilot["sha"](pilot["json_bytes"]([
        {key: row[key] for key in ("rel_path", "size", "sha256")} for row in observed
    ]))
    differences += source_hash != receipt["inventory_sha256"]
    expected_target_hash = receipt["expected_target_inventory_sha256"]
    differences += target_hash != expected_target_hash
    return {
        "status": "ok" if differences == 0 else "conflict",
        "differences": differences,
        "source_count": len(observed),
        "source_enumeration_failures": len(failures),
        "new_enumeration_failures": new_failures,
        "verified_targets": len(indexed_targets),
        "source_inventory_sha256": source_hash,
        "target_inventory_sha256": target_hash,
        "expected_target_inventory_sha256": expected_target_hash,
        "locations": [".runtime/migration-pilot-boride/migration-receipt.reconciled.json:1"],
    }


class _WorkbenchReads(WorkbenchReads):
    """Legacy Host assembly for the shared request-local reader."""

    def __init__(self, layout, project, version, config, read_entry):
        literals = set()

        def observed_entry(key):
            value = read_entry(key)
            if value:
                literals.update((key.encode("utf-8"), value.encode("utf-8")))
            return value

        server, artifacts, dataset = open_workbench_read(
            layout, project, version, config, read_entry=observed_entry if read_entry else None
        )
        super().__init__(project, version, server=server, artifacts=artifacts,
                         dataset=dataset, protected_literals=literals)


def _read_page(layout, project, version, registration, command, *, read_entry):
    _validate_status(command)
    if not read_entry:
        raise Rejection("ACCESS_DENIED", "page:grant")
    reads = _WorkbenchReads(
        layout, project, version, {"artifacts": registration["artifacts"]}, read_entry
    )
    return read_page(reads, command)


def _status(
    layout: StorageLayout,
    project: str,
    version: int,
    config: dict,
    state: dict,
    *,
    read_entry=None,
) -> dict:
    reads = _WorkbenchReads(layout, project, version, config, read_entry)
    workfiles = {}
    if read_entry is not None:
        try:
            workfiles["identity"] = reads.project_read("identity", "identity")
        except Rejection as exc:
            return unavailable(exc.error["code"])
        content = workfiles["content"] = {"schema_version": 1}
    for kind in SECTIONS:
        if read_entry is None:
            workfiles[kind] = reads.artifacts.status(kind)
            continue
        try:
            grant = reads.project_read(kind, kind)
            workfiles[kind] = {
                "status": "ready",
                "version": grant["version"],
                "locations": [SOURCES[kind][0] + ":1"],
            }
            content[kind] = describe_snapshot(
                reads.artifacts.read_snapshot(
                    kind, grant["version"], protected_literals=tuple(reads.literals)
                )
            )
        except Rejection as exc:
            failure = unavailable(exc.error["code"])
            workfiles.setdefault(kind, failure)
            content[kind] = failure
    try:
        evidence_result = _evidence_summary(reads, config, formal=read_entry is not None)
    except Rejection as exc:
        evidence_result = unavailable(exc.error["code"])
    if read_entry is not None:
        workfiles["read_receipts"] = reads.receipts
    return state | workfiles | {"evidence": evidence_result}


def execute_toolbox(command, *, catalog=None):
    """Dispatch against a Host-owned, session-lived catalog when available."""
    from .workbench_tools import Provider, WorkbenchTools

    fields = {
        "list": ({"category"}, {"provider", "cursor", "revision"}),
        "detail": ({"toolKey", "revision"}, {"section", "cursor"}),
        "select": ({"toolKey", "revision", "enabled", "expectedSessionRevision"}, set()),
    }
    action = command.get("action")
    if command.get("name") != "toolbox" or action not in fields:
        raise Rejection("INVALID_PARAMETER", "command:toolbox")
    required, optional = fields[action]
    kwargs = {key: value for key, value in command.items() if key not in {"name", "action"}}
    if not required <= kwargs.keys() <= required | optional:
        raise Rejection("INVALID_PARAMETER", "command:toolbox")
    for key, value in kwargs.items():
        if key == "enabled":
            valid = type(value) is bool
        elif key == "expectedSessionRevision":
            valid = type(value) is int and 0 <= value <= 2**53 - 1
        else:
            valid = isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9_.:/-]{1,150}", value))
        if not valid:
            raise Rejection("INVALID_PARAMETER", "command:toolbox")
    if catalog is None:
        if action != "list":
            return unavailable("SESSION_CONTROL_UNAVAILABLE") if action == "select" else {
                "status": "denied", "code": "ACCESS_DENIED",
            }
        if any(key in kwargs for key in ("provider", "cursor", "revision")):
            return {"status": "denied", "code": "ACCESS_DENIED"}
        catalog = WorkbenchTools(
            [Provider(kind, kind, lambda: None) for kind in ("mcp", "skill", "deposit")],
            lambda: None,
        )
    if action == "list":
        if (kwargs["category"] not in {"all", "mcp", "skill", "deposit"}
                or ("cursor" in kwargs and ("revision" not in kwargs or "provider" in kwargs))
                or ("revision" in kwargs and "cursor" not in kwargs)):
            raise Rejection("INVALID_PARAMETER", "command:toolbox")
        return catalog.list_catalog(**kwargs)
    if action == "detail":
        return catalog.describe_tool(
            kwargs.pop("toolKey"), kwargs.pop("revision"), **kwargs,
        )
    return catalog.set_session_tool_enabled(
        kwargs["toolKey"], kwargs["enabled"], kwargs["revision"], kwargs["expectedSessionRevision"],
    )


async def _memory_view(memory, command, *, authorize, search_projection, formal=False):
    name, action = command["name"], command["action"]
    if action == "overview" and command == {"name": "memory", "action": "overview"}:
        return await memory.overview()
    common = {"name", "action", "snapshot_id"}
    fields = {
        ("rollback", "list"): (set(), {"after"}),
        ("memory", "browse"): ({"zone", "kind"}, {"after"}),
        ("memory", "detail"): ({"memory_id"}, set()),
        ("memory", "review"): (set(), {"after"}),
        ("memory", "search"): ({"mode", "kind", "query"}, {"after"}),
    }
    if (name, action) == ("rollback", "list") and command.keys() == {"name", "action"}:
        return await memory.overview(history_only=True)
    if (name, action) not in fields:
        raise Rejection("INVALID_PARAMETER", "command:memory")
    required, optional = fields[name, action]
    if not common | required <= command.keys() <= common | required | optional:
        raise Rejection("INVALID_PARAMETER", "command:memory")
    if memory.review_projection is None:
        raise Rejection("REVIEW_SNAPSHOT_EXPIRED", "memory:snapshot")
    rollback_writable = False

    async def authorize_view(conn):
        nonlocal rollback_writable
        await authorize(conn)
        if name == "rollback" and not formal:
            rollback_writable = bool(await conn.fetchval(
                "SELECT to_regclass($1) IS NOT NULL", f'"{memory.schema}".rollback_request',
            ))

    await memory.validate_snapshot(command["snapshot_id"], authorize=authorize_view)
    after = command.get("after")
    if name == "rollback":
        return memory.history_view(before_epoch=after) | {"rollback_writable": rollback_writable}
    if action == "browse":
        return await memory.browse(command["zone"], command["kind"], after=after)
    if action == "detail":
        return await memory.detail(command["memory_id"])
    if action == "review":
        return await memory.review_page(after=after)
    query, kind = command["query"], command["kind"]
    if command["mode"] == "pending":
        return await memory.browse("pending", kind, after=after, query=query)
    if command["mode"] != "authoritative" or kind != "all":
        raise Rejection("INVALID_PARAMETER", "command:search")
    if search_projection is not None:
        return memory.ranked_view(search_projection, after=after, query=query)
    if after is not None:
        raise Rejection("INVALID_CURSOR", "memory:search")
    return await memory.find_ranked(query)


def _configured_memory(config):
    options = config.get("memory")
    if not isinstance(options, dict):
        return None
    schema, postgres = options.get("schema"), options.get("postgres")
    if not isinstance(schema, str) or not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", schema):
        return None
    if not isinstance(postgres, dict) or not all(
        isinstance(postgres.get(key), str) and postgres[key].strip()
        for key in ("host", "database", "user")
    ):
        return None
    port = postgres.get("port")
    if type(port) is not int or not 1 <= port <= 65535:
        return None
    try:
        root = Path(options["root"])
        if root.is_absolute() and root.is_dir():
            return options
    except (KeyError, TypeError, ValueError, OSError):
        pass
    return None


def _semantic_search_available(options):
    url = options.get("qdrant_url")
    snapshot = options.get("embedding_snapshot")
    try:
        return bool(isinstance(url, str) and url.strip() and snapshot and Path(snapshot).is_dir())
    except (TypeError, ValueError, OSError):
        return False


def _memory_capabilities(project, config, *, phase, formal, review_authorized) -> dict:
    options = _configured_memory(config)
    readable = options is not None
    writable = readable and not formal and phase is not WorkflowPhase.ARCHIVED
    return {
        "overview": readable,
        "browse": readable,
        "review": readable,
        "history": readable,
        "rollback": writable and _rollback_available(project, config),
        "semantic_search": readable and _semantic_search_available(options),
        "review_write": writable and review_authorized is True
        and options.get("access_mode") == "review_write",
    }


def _memory_status(project, config, *, phase, formal, review_authorized):
    capabilities = _memory_capabilities(
        project, config, phase=phase, formal=formal, review_authorized=review_authorized,
    )
    result = {"memory_capabilities": capabilities}
    if not capabilities["overview"]:
        result["memory_reason"] = "MEMORY_UNBOUND"
    return result


async def _formal_memory_read(memory, command, *, authorize, search_projection):
    try:
        import asyncpg
    except ImportError:
        return unavailable("BACKEND_UNAVAILABLE")

    async def authorize_view(conn):
        await authorize(conn)
        # Older TiMem stores can have records before the review queue is installed.
        if command["action"] == "review":
            await conn.fetchval(
                f'SELECT 1 FROM "{memory.schema}".review_item '
                f'JOIN "{memory.schema}".review_batch USING (batch_id) LIMIT 0'
            )

    try:
        await authorize(None)
        if command["action"] == "search" and command.get("mode") == "authoritative":
            if not _semantic_search_available(memory.options):
                return unavailable("MEMORY_SEARCH_UNAVAILABLE")
        result = await _memory_view(
            memory, command, authorize=authorize_view, search_projection=search_projection, formal=True,
        )
        await authorize(None)
        return result
    except Rejection as exc:
        if exc.status == "unavailable":
            return unavailable(exc.error["code"])
        raise
    except (asyncpg.UndefinedTableError, asyncpg.UndefinedColumnError, asyncpg.InvalidSchemaNameError):
        return unavailable("MEMORY_SCHEMA_INCOMPLETE")
    except asyncpg.InsufficientPrivilegeError:
        return unavailable("ACCESS_DENIED")
    except (OSError, asyncpg.PostgresError, asyncpg.InterfaceError):
        return unavailable("BACKEND_UNAVAILABLE")


def _rollback_available(project, config):
    from .knowledge.workbench_rollback import RollbackStore

    options = config.get("memory", {})
    if options.get("access_mode") == "read_only" or not (
        options.get("qdrant_url") or options.get("qdrant_dir")
    ):
        return False
    try:
        RollbackStore(project, options["schema"], options["postgres"], None)
    except (KeyError, ValueError):
        return False
    return True


def execute_materials(command, *, binding=None, registry=None, grants=None, audit=None, control=None):
    """Dispatch a manual read using dependencies resolved by the trusted Host."""
    from . import workbench_material_sources as materials

    if not isinstance(command, dict) or command.keys() != {"name", "line"} or command["name"] != "materials":
        return {"status": "rejected", "code": "INVALID_PARAMETER"}
    line = command["line"]
    if line == "sources":
        line = "/materials sources"
    try:
        action, _ = materials.parse_material_command(line)
    except materials.MaterialError as exc:
        return materials._error(exc.code)
    if binding is None:
        if action != "sources":
            return {"status": "denied", "code": "ACCESS_DENIED"}
        return materials._envelope(materials._directory(()), {})
    if registry is None or grants is None or audit is None:
        return unavailable("BACKEND_UNAVAILABLE")
    return materials.execute_material_command(
        binding, line, registry=registry, grants=grants, audit=audit, control=control,
    )


def execute_literature(command, *, binding=None, project="unbound", version=1):
    """Keep a registered LiteratureBinding alive across calls so its tokens stay scoped."""
    from .mcp import workbench_literature as literature

    if binding is None:
        binding = literature.LiteratureBinding(project, version, {}, lambda _: False)
    if command == {"view": "literature.sources"}:
        with binding._lock:
            state = binding._state
            sources = [
                slot for slot, registration in state.registrations.items()
                if slot != "evidence" and binding._allowed(literature._grant(
                    state, slot, registration.source, "members" if slot == "library" else "catalog",
                ))
            ]
            if binding._state is not state:
                return dict(literature.DENIED)
        return {"status": "ok", "schema_version": 1, "view": "literature.sources", "sources": sources}
    return literature.dispatch_literature_read(binding, command)


_DENIED = {"status": "denied", "code": "ACCESS_DENIED"}
_EXPIRED_PAGE_GRANT = {"status": "denied", "code": "PAGE_GRANT_EXPIRED"}
_INVALID = {"status": "rejected", "code": "INVALID_PARAMETER"}
_FILES_ARGS = {
    "files.catalog": (),
    "files.list": ("group", "cursor"),
    "files.artifact": ("kind", "ownership_version", "version", "sha256", "offset", "line_limit", "page_token"),
    "files.page": ("file_handle", "snapshot_id", "offset", "line_limit", "page_token"),
}


def _read_command(command, grammar):
    if not isinstance(command, dict) or command.get("name") != "status":
        return None
    view = command.get("view")
    if not isinstance(view, str) or view not in grammar:
        return None
    fields = grammar[view]
    if set(command) != {"name", "view", *fields}:
        return None
    return view, {key: command[key] for key in fields}


def _retire_expired_artifact_grant(files, binding, args):
    # The file service deliberately combines grant failures. Only identify expiry
    # for the exact grant still held by this binding and artifact.
    kind = args["kind"]
    ownership, version = args["ownership_version"], args["version"]
    if not isinstance(kind, str) or type(ownership) is not int or type(version) is not int:
        return False
    with files._lock:
        try:
            generation = files._generation(binding)
        except Rejection:
            return False
        entry = generation.entries.get(kind)
        grant = generation.grants.get(kind)
        if (
            entry is None
            or grant is None
            or kind in generation.queues
            or args["page_token"] != grant.nonce
            or grant.expires > files._clock()
            or (ownership, version, args["sha256"]) != (binding.ownership_version, entry.version, entry.proof.digest)
        ):
            return False
        del generation.grants[kind]
        return True


def execute_files(command, *, files=None, binding=None):
    """Dispatch with the same server-side WorkbenchFiles binding on every page."""
    parsed = _read_command(command, _FILES_ARGS)
    if parsed is None:
        return dict(_INVALID)
    if files is None or binding is None:
        return dict(_DENIED)
    view, args = parsed
    operation = {
        "files.catalog": files.catalog,
        "files.list": files.list_project_files,
        "files.artifact": files.read_artifact_page,
        "files.page": files.read_project_file_page,
    }[view]
    result = operation(binding, **args)
    if (view == "files.artifact" and result.get("code") == "ACCESS_DENIED"
            and _retire_expired_artifact_grant(files, binding, args)):
        return dict(_EXPIRED_PAGE_GRANT)
    return result


def execute_collaboration(command, *, binding=None, verify_identity=None, hold_publication=None,
                          readers=None, started_at=None):
    from .workbench_collaboration import read_collaboration

    grammar = {"collaboration": (), "collaboration.ledger": (), "collaboration.receipt": ("handle",),
               "collaboration.scan": ("handle", "cursor") if isinstance(command, dict) and "cursor" in command else ("handle",)}
    parsed = _read_command(command, grammar)
    if parsed is None:
        return dict(_INVALID)
    if binding is None or verify_identity is None or hold_publication is None:
        return dict(_DENIED)
    view, _ = parsed
    return asyncio.run(read_collaboration(
        binding, str(uuid4()), verify_identity=verify_identity, hold_publication=hold_publication,
        readers=readers, command={"name": "status"} if view == "collaboration" else command,
        started_at=started_at,
        publish=lambda reply: _attach_rsi_selectors(reply, readers or {}),
    ))


def _attach_rsi_selectors(reply, readers):
    for key in ("scan", "receipt"):
        slot = reply.get("rsi", {}).get(key)
        if slot and slot["status"] == "ready":
            slot["handle"] = readers[key].handle


def _formal_registry():
    # Older in-process callers inject a single-pin Path through this export.
    if isinstance(FORMAL_BINDING, FormalReadRegistry):
        return FORMAL_BINDING
    return FormalReadRegistry(FORMAL_BINDING)


def _formal_read_registration(project, version, config):
    registration = _formal_registry().snapshot().authorize(project, version, config)
    key = SCICRUCIBLE_CREDENTIAL_PREFIX + project
    return registration, lambda requested: "local-read-only" if requested == key else None


def _formal_collaboration(project, version, config, command):
    from .workbench_collaboration import Binding, RegisteredRead, read_workflow_facts

    started_at = monotonic()
    registration, grant = _formal_read_registration(project, version, config)
    layout = StorageLayout(Path(registration["state_root"]))
    binding = Binding(str(uuid4()), 0, project, version, project_root=layout.project_dir(project))

    async def identity(current, request_id, _deadline):
        # Each invocation has its own MCP request and receipt state, including the final recheck.
        def read():
            reads = _WorkbenchReads(layout, project, version, registration, grant)
            return receipt({"request_id": request_id, "capability_id": PROJECT_READ},
                           result=reads.project_read("identity", "identity"))
        return await asyncio.to_thread(read)

    def source(ref, source_version, read):
        async def project_source(current, request_id, _deadline):
            projection = await asyncio.to_thread(read, current)
            return receipt({"request_id": request_id, "capability_id": PROJECT_READ}, result={
                "project_id": project, "ownership_version": version,
                "resource_ref": ref, "version": source_version, "projection": projection,
            })
        return RegisteredRead(PROJECT_READ, ref, source_version, project_source)

    def results(_current):
        reads = _WorkbenchReads(layout, project, version, registration, grant)
        authorized = reads.project_read("results", "results")
        snap = reads.artifacts.read_snapshot(
            "results", authorized["version"], protected_literals=tuple(reads.literals),
        )
        reads.project_read("results", "results_recheck")
        return {"status": "ready", "body": snap.body,
                "descriptor": {"version": snap.version, "sha256": snap.sha256}}

    readers = {
        "phase": source(f"workflow:project/{project}/v{version}", version,
                        lambda current: read_workflow_facts(current, layout)),
    }
    entry = registration.get("artifacts", {}).get("results")
    if entry:
        readers["results"] = source("mcp:workbench/results", entry["version"], results)
    # This worker is scoped to one command. The Node Host owns session revocation
    # and checks the same binding and generation again before returning the frame.
    return execute_collaboration(command, binding=binding, verify_identity=identity,
                                 hold_publication=lambda *_: nullcontext(True),
                                 readers=readers, started_at=started_at)


def _bind_formal_files(files, project, version, config):
    from .workbench_files import RegisteredArtifacts

    registration, grant = _formal_read_registration(project, version, config)
    return files.bind(str(uuid4()), RegisteredArtifacts(registration, grant))


def _file_frame(result):
    encoded = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    if len(encoded.encode("utf-8")) + 2 >= 120_000:
        encoded = json.dumps(unavailable("RESPONSE_TOO_LARGE"))
    print(encoded, flush=True)


def _handoff_files(files, binding, result):
    from .workbench_files import _check_text, _open_windows, _read_open

    # Re-pin only the file versions the backend is about to expose, through Host
    # acceptance of the frame. The backend has already verified authorization.
    view = result.get("view")
    targets = {}
    if view == "files.catalog":
        targets = {key: row for key, row in result["artifacts"].items() if "page_token" in row}
    elif view == "files.list":
        targets = {row["file_handle"]: row for row in result["list"]["rows"] if "page_token" in row}
    elif view in ("page", "files.page") and result["status"] == "ok":
        targets = {result.get("kind") or result["handle"]: result}
    with ExitStack() as pinned:
        try:
            with files._lock:
                generation = files._generation(binding)
                for key, descriptor in targets.items():
                    entry = generation.entries[key]
                    stream, identity = pinned.enter_context(_open_windows(entry.target, final=True))
                    checked, snapshot = _read_open(stream, identity, entry.kind)
                    if checked != entry.proof or descriptor["sha256"] != checked.digest:
                        raise Rejection("CONTENT_CHANGED", "workbench:files-handoff")
                    _check_text(snapshot, binding.reader)
                # The authority must still accept the exact current binding.
                if result["status"] == "ok":
                    binding.reader.authorize("identity")
        except (OSError, KeyError, Rejection) as exc:
            for key, descriptor in targets.items():
                files.invalidate_file(binding, key, page_token=descriptor["page_token"])
            code = exc.error["code"] if isinstance(exc, Rejection) else "CONTENT_CHANGED"
            result = {"status": "rejected", "code": code}
        _file_frame(result)
        return sys.stdin.readline() == "ack\n"


def _serve_files():
    from .workbench_files import WorkbenchFiles

    with WorkbenchFiles() as files:
        try:
            request = json.loads(sys.stdin.readline())
            project, version, config = (request[key] for key in ("project_id", "ownership_version", "config"))
            binding = _bind_formal_files(files, project, version, config)
        except (KeyError, TypeError, ValueError, OSError, Rejection):
            _file_frame(_DENIED)
            return
        while True:
            command = request.get("command")
            try:
                result = execute_files(command, files=files, binding=binding)
            except Exception:
                result = unavailable("BACKEND_UNAVAILABLE")
            if not _handoff_files(files, binding, result):
                return
            line = sys.stdin.readline()
            if not line:
                return
            request = {"command": json.loads(line)}


def execute(project: str, version: int, config: dict, command: dict, *,
            review_projection=None, search_projection=None, authorize_host=None,
            review_authorized=False) -> dict:
    if not PROJECT_ID.fullmatch(project) or project.endswith("."):
        raise Rejection("INVALID_IDENTITY", "project:id")
    if not isinstance(command, dict) or not isinstance(command.get("name"), str):
        raise Rejection("INVALID_PARAMETER", "command:name")
    view = command.get("view")
    if command["name"] == "status" and isinstance(view, str):
        if view.startswith("files."):
            from .workbench_files import WorkbenchFiles

            # Page grants persist only in the Host's --files-reader worker.
            with WorkbenchFiles() as files:
                binding = _bind_formal_files(files, project, version, config)
                return execute_files(command, files=files, binding=binding)
        if view == "collaboration" or view.startswith("collaboration."):
            return _formal_collaboration(project, version, config, command)
    literature = command["name"] == "status" and isinstance(command.get("view"), str) and command["view"].startswith("literature.")
    materials = command["name"] == "materials"
    if command["name"] == "status" and not literature:
        _validate_status(command)
    layout = StorageLayout(Path(config["state_root"]))
    project_dir = scoped_path(layout.project_dir(project), layout.root)
    registry = _formal_registry()
    snapshot = registry.snapshot()
    if snapshot.protects(project, project_dir, config.get("access_mode")):
        memory_read = (
            command["name"] == "memory" and command.get("action") in FORMAL_MEMORY_READS
            or command["name"] == "rollback" and command.get("action") == "list"
        )
        if command["name"] != "status" and not materials and not memory_read:
            return {"status": "rejected", "code": "READ_ONLY"}
        registration = snapshot.authorize(project, version, config)
        if materials:
            return execute_materials(command)
        if literature:
            return execute_literature({key: value for key, value in command.items() if key != "name"},
                                      project=project, version=version)
        # Only this per-invocation Host worker installs the local logical grant.
        # The shared stdio factory retains its independent entry provider.
        entry = SCICRUCIBLE_CREDENTIAL_PREFIX + project

        def read_grant(key):
            return "local-read-only" if key == entry else None

        if command.get("view") == "page":
            return _read_page(
                layout, project, version, registration, command, read_entry=read_grant
            )
        events = EventStore(layout).read(project)
        if not events:
            return unavailable("PROJECT_NOT_FOUND")
        if memory_read:
            options = _configured_memory(config)
            if options is None:
                return unavailable("MEMORY_UNBOUND")
            reads = _WorkbenchReads(layout, project, version, registration, read_grant)

            async def authorize(_conn):
                reads.project_read("identity", "identity")

            try:
                memory = WorkbenchMemory(
                    project, options, ownership_version=version, actor=config.get("review_actor"),
                    review_projection=review_projection,
                )
            except (OSError, ValueError):
                return unavailable("MEMORY_UNBOUND")
            return asyncio.run(_formal_memory_read(
                memory, command, authorize=authorize, search_projection=search_projection,
            ))
        state = fold_events(events)
        return _status(
            layout,
            project,
            version,
            registration,
            {
                "status": "ok",
                "project_id": project,
                "phase": state.phase.value,
                "revision": state.revision,
                "ownership_version": version,
                "locations": [f"projects/{project}/events.jsonl:{state.revision}"],
                **_memory_status(project, config, phase=state.phase, formal=True,
                                 review_authorized=False),
            },
            read_entry=read_grant,
        )
    if materials:
        return execute_materials(command)
    if literature:
        return execute_literature({key: value for key, value in command.items() if key != "name"},
                                  project=project, version=version)
    if command.get("view") == "page":
        raise Rejection("ACCESS_DENIED", "page:grant")
    events = EventStore(layout)
    workflow = WorkflowService(events)
    actor = config.get("actor", "dsh-workbench")
    name = command["name"]
    present = bool(events.read(project))
    state = workflow.status(project) if present else None

    def visible_state():
        current = workflow.status(project)
        return {
            "status": "ok", "project_id": project, "phase": current.phase.value,
            "revision": current.revision, "ownership_version": version,
            "locations": [f"projects/{project}/events.jsonl:{current.revision}"],
        }

    def create():
        try:
            workflow.create_project(project, actor)
        except EventStoreRevisionConflict:
            if not events.read(project):
                raise
        return visible_state()

    async def queue_summary(source):
        memory = WorkbenchMemory(project, config["memory"])
        summary = await memory.summarize(include_classified=True)
        if summary["status"] == "ok":
            review = MemoryReview(memory, actor, version)
            summary["review_items"] = await review.enqueue(
                name + ":" + summary["memory_id"], [summary["memory_id"]], source,
            )
        return summary

    if name == "import":
        if "migration" not in config:
            return unavailable("MIGRATION_UNBOUND")
        dry_run = command["dry_run"]
        if not dry_run and state and state.phase is WorkflowPhase.ARCHIVED:
            return {"status": "rejected", "code": "PROJECT_ARCHIVED"}
        report = migration_audit(config["migration"], command["path"])
        report.update(dry_run=dry_run, memory_status="pending")
        if not dry_run and report["status"] == "ok" and not report["new_enumeration_failures"]:
            if "memory" in config:
                summary = asyncio.run(queue_summary("legacy"))
                if summary["status"] != "ok":
                    return summary
                report.update(memory_status=summary["memory_status"], review_items=summary["review_items"])
            report["project"] = create() if not present else visible_state()
        return report
    if name == "new":
        if state and state.phase is WorkflowPhase.ARCHIVED:
            return {"status": "rejected", "code": "PROJECT_ARCHIVED"}
        return visible_state() if present else create()
    if not present:
        return unavailable("PROJECT_NOT_FOUND")
    if name == "archive":
        if state.phase is not WorkflowPhase.ARCHIVED:
            try:
                workflow.archive_project(project, actor)
            except EventStoreRevisionConflict:
                if workflow.status(project).phase is not WorkflowPhase.ARCHIVED:
                    raise
        return visible_state()
    if name == "status":
        visible = visible_state()
        return _status(layout, project, version, config, visible | _memory_status(
            project, config, phase=WorkflowPhase(visible["phase"]), formal=False,
            review_authorized=review_authorized,
        ))
    if name not in {"find", "summarize", "review", "memory", "rollback"}:
        raise Rejection("INVALID_PARAMETER", "command:name")
    action = command.get("action")
    mutating = name == "summarize" or (name == "review" and action != "list") or (name == "rollback" and action == "to")
    if mutating and state.phase is WorkflowPhase.ARCHIVED:
        return {"status": "rejected", "code": "PROJECT_ARCHIVED"}
    if "memory" not in config:
        return unavailable("MEMORY_UNBOUND")
    if name == "summarize":
        return asyncio.run(queue_summary("model_generated"))
    review_actor = config.get("review_actor", actor)
    memory = WorkbenchMemory(
        project, config["memory"], ownership_version=version, actor=review_actor,
        review_projection=review_projection,
    )
    if name == "memory" and command == {"name": "memory", "action": "render"}:
        return asyncio.run(render_context(memory))

    async def authorize(_conn):
        if not events.read(project):
            raise Rejection("PROJECT_NOT_FOUND", "memory:project")

    if name == "rollback" and action == "to":
        from .knowledge.workbench_rollback import RollbackStore

        args = {"expected_head", "target_epoch", "expected_snapshot_id", "operation_id", "resume"}
        if command.keys() != args | {"name", "action", "ownership_version"}:
            raise Rejection("INVALID_PARAMETER", "command:rollback")
        if type(command["ownership_version"]) is not int or command["ownership_version"] != version:
            raise Rejection("BINDING_VERSION_MISMATCH", "identity:binding-version")
        if authorize_host is None:
            raise Rejection("ACCESS_DENIED", "rollback:host")
        if not _rollback_available(project, config):
            return unavailable("SCRATCH_MEMORY_REQUIRED")
        store = RollbackStore(project, memory.schema, memory.options["postgres"], None, registry=registry)

        async def authorize_rollback(conn):
            await authorize(conn)
            if workflow.status(project).phase is WorkflowPhase.ARCHIVED:
                raise Rejection("PROJECT_ARCHIVED", "rollback:project")
            if config.get("access_mode") == "read_only" or not authorize_host():
                raise Rejection("ACCESS_DENIED", "rollback:host")

        return asyncio.run(store.rollback_desktop(
            project_dir=layout.project_dir(project), authorize=authorize_rollback,
            ownership_version=version, actor=review_actor, vector_options=memory.options,
            access_mode=config.get("access_mode", "read_write"),
            **{key: command[key] for key in args},
        ))
    if name in {"memory", "rollback"}:
        return asyncio.run(_memory_view(
            memory, command, authorize=authorize, search_projection=search_projection,
        ))
    if name == "find":
        include = command.get("include_quarantine", False)
        if type(include) is not bool:
            raise Rejection("INVALID_PARAMETER", "command:find")
        return asyncio.run(memory.find(command["query"], include_quarantine=include))
    review = MemoryReview(memory, config.get("review_actor", actor), version)
    if command["action"] == "list":
        return asyncio.run(review.listing(command.get("after", "")))
    if not _memory_capabilities(
        project, config, phase=state.phase, formal=False, review_authorized=review_authorized,
    )["review_write"]:
        return {"status": "rejected", "code": "READ_ONLY"}
    return asyncio.run(review.decide(command))


def main():
    try:
        request = json.loads(sys.stdin.readline())
        command = request["command"]
        if request.get("panel_toolbox") is True:
            result = execute_toolbox(command)
        else:
            def authorize_host():
                print('{"authorize_rollback":true}', flush=True)
                return sys.stdin.readline() == "allow\n"

            result = execute(
                request["project_id"], request["ownership_version"], request["config"], command,
                review_projection=request.get("review_projection"),
                search_projection=request.get("search_projection"),
                authorize_host=authorize_host if request.get("interactive_rollback") is True else None,
                review_authorized=request.get("review_authorized") is True,
            )
    except Rejection as exc:
        result = {"status": exc.status, "code": exc.error["code"]}
    except Exception:
        # Keep native backend diagnostics and any private values inside the worker.
        result = unavailable("BACKEND_UNAVAILABLE")
    if isinstance(result, dict) and ("review_projection" in result or "search_projection" in result):
        sys.stdout.buffer.write(worker_frame(result))
        return
    encoded = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    if result.get("view") == "page" and len(encoded.encode("utf-8")) + 2 > 120_000:
        encoded = json.dumps(unavailable("RESPONSE_TOO_LARGE"))
    print(encoded)


if __name__ == "__main__":
    _serve_files() if sys.argv[1:] == ["--files-reader"] else main()
