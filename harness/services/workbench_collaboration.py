"""Read-only F3d projections for a Host-owned workbench binding.

The Host supplies registered readers and a publication guard shared with the
binding authority. No command or tool is registered by importing this module.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import sqlite3
from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager, closing
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
from time import monotonic
from uuid import uuid4

from llm_materials.storage.event_store import EventStore
from llm_materials.storage.layout import PROJECT_ID, StorageLayout
from llm_materials.workflow.artifacts import ResearchArtifactStore, ResearchArtifactType
from llm_materials.workflow.states import WorkflowPhase, fold_events

from .mcp import Rejection, require_ref, scoped_path
from .mcp.workbench_read import WorkbenchArtifacts


_IDENTITY_SECONDS = 2
_SOURCE_SECONDS = 8
_TOTAL_SECONDS = 10
_MAX_COUNT = (1 << 53) - 1
_MAX_RESULTS_BYTES = 64 * 1024
_MAX_PROJECTION_BYTES = 120_000
_MAX_ROWS = 50
_DIGEST = re.compile(r"[0-9a-f]{64}")
_PROJECT_READ = "materials.project.read"
_COUNTERS = ("project_write_count", "external_write_count", "external_submit_count")
_LEDGER_VIEW = "collaboration.ledger"
_LEDGER_DEFINITIONS = {
    "event_count": "execution_event.count",
    "last_rowid": "execution_event.max_rowid",
    "submission_intents": "submission_intent.count",
    "scheduler_receipts": "execution_attempt.count_non_null_scheduler_job_id",
}
_LEDGER_SQL = """
    SELECT count(*), coalesce(max(rowid), 0),
           (SELECT count(*) FROM submission_intent),
           (SELECT count(scheduler_job_id) FROM execution_attempt)
    FROM execution_event
"""
_METRICS = (
    "total_count", "active_count", "unsubmitted_count", "needs_attention_count",
    "scheduler_success_count", "scheduler_failure_count", "output_complete_count",
    "scientifically_accepted_count",
)
_FLAGS = ("reconcile_only", "refill_paused")
_STEP_FIELDS = {
    1: ("objective", "scope", "acceptance_conditions"),
    2: ("material_representation", "composition", "scope", "exclusions"),
    3: ("capabilities", "action_readiness"),
    4: ("task_ref", "version", "changes"),
    5: ("policy_hash", "actor", "role_bindings", "recusal_conditions"),
    6: ("steps", "gates"),
    7: ("authorization_ref", "method", "environment", "seeds", "batches", "threads",
        "timeout", "budget", "stop_conditions"),
    8: ("sediment",),
    9: ("parent_version", "changes", "content_hash", "approved_hash", "actor", "frozen_at"),
}
_SUMMARY_SOURCES = ("phase", "results", "wizard", "freeze", "confirmation")
_RSI_RECEIPTS = {
    "awaiting_acceptance": None, "accepted": "acceptance_ref",
    "awaiting_publication": "acceptance_ref", "published": "publication_ref",
    "needs_reconciliation": None, "rolled_back": "rollback_ref",
}

Json = dict[str, object]


@dataclass(frozen=True)
class LedgerRegistration:
    project_root: Path
    ledger_path: Path
    context_sha256: str
    source_ref: str
    # The authority must acquire a single committed snapshot of this exact path
    # without writing the project, and return a self-contained SQLite image.
    snapshot: Callable[[Path, float], bytes] | None


@dataclass(frozen=True)
class Binding:
    session_id: str
    generation: int
    project_id: str
    ownership_version: int
    ledger: LedgerRegistration | None = None
    project_root: Path | None = None


Read = Callable[[Binding, str, float], Awaitable[Json]]
PublicationGuard = Callable[[Binding, str, Json], AbstractContextManager[bool]]


@dataclass(frozen=True)
class RegisteredRead:
    capability_id: str
    source_ref: str
    version: int
    read: Read
    handle: str | None = None
    cursor: str | None = None


def _denied() -> Json:
    return {"status": "denied", "code": "ACCESS_DENIED"}


def _timeout(code: str = "SOURCE_TIMEOUT") -> Json:
    return {"status": "timeout", "code": code}


def _unavailable(code: str = "SOURCE_READ_FAILED") -> Json:
    return {"status": "unavailable", "code": code}


def _ref(value: object) -> bool:
    try:
        require_ref(value, "collaboration:source")
    except Rejection:
        return False
    return True


def _digest(value: object) -> bool:
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


def _count(value: object, minimum: int = 0) -> bool:
    return type(value) is int and minimum <= value <= _MAX_COUNT


def _same_identity(data: Json, binding: Binding) -> bool:
    version = data.get("ownership_version")
    return (
        data.get("project_id") == binding.project_id
        and _count(version, 1)
        and version == binding.ownership_version
    )


def _envelope(binding: Binding, view: str, **body: object) -> Json:
    return {
        "status": "ok", "schema_version": 1, "view": view,
        "project_id": binding.project_id, "ownership_version": binding.ownership_version,
        **body,
    }


def _unique_object(pairs: list[tuple[str, object]]) -> Json:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError("invalid JSON constant")


def read_execution_watermark(binding: Binding, *, deadline: float | None = None) -> Json:
    """Read an independently granted ledger, after the caller verifies identity."""
    grant = binding.ledger
    if grant is None:
        return _envelope(binding, _LEDGER_VIEW, ledger={"status": "unbound"})
    deadline = monotonic() + _SOURCE_SECONDS if deadline is None else deadline
    failed = _unavailable("LEDGER_READ_FAILED")
    try:
        if monotonic() >= deadline:
            raise TimeoutError
        if (
            grant.snapshot is None or not _ref(grant.source_ref)
            or grant.project_root != binding.project_root
        ):
            raise ValueError("missing ledger snapshot provider or reference")
        root = grant.project_root
        context_path = scoped_path(root / "execution-context.json", root)
        with context_path.open("rb") as stream:
            body = stream.read(_MAX_RESULTS_BYTES + 1)
        if len(body) > _MAX_RESULTS_BYTES or sha256(body).hexdigest() != grant.context_sha256:
            raise ValueError("execution context changed")
        context = json.loads(body, object_pairs_hook=_unique_object)
        if not isinstance(context, dict):
            raise ValueError("invalid execution context")
        # Older native contexts carry only paths. The registered SHA pins that
        # version; verify explicit project/ownership fields when present.
        if not _same_identity({
            "project_id": binding.project_id, "ownership_version": binding.ownership_version,
        } | context, binding):
            raise ValueError("execution context identity changed")
        selected = Path(context["ledger_path"])
        if selected.is_absolute() or selected.anchor:
            raise ValueError("ledger path must be relative to the project")
        ledger = scoped_path(root / selected, root)
        if ledger != grant.ledger_path or not ledger.is_file():
            raise ValueError("ledger is outside its registered target")

        if monotonic() >= deadline:
            raise TimeoutError
        image = grant.snapshot(ledger, deadline)
        if monotonic() >= deadline:
            raise TimeoutError
        # Deserializing a WAL-mode main-file image omits committed WAL frames.
        # The provider must materialize a standalone rollback-mode snapshot.
        if (
            not isinstance(image, bytes) or not image.startswith(b"SQLite format 3\x00")
            or image[18:20] != b"\x01\x01"
        ):
            raise ValueError("snapshot is not a standalone SQLite image")
        with closing(sqlite3.connect(":memory:", timeout=0)) as db:
            db.deserialize(image)
            db.execute("PRAGMA trusted_schema = OFF")
            db.execute("PRAGMA query_only = ON")
            db.execute("PRAGMA temp_store = MEMORY")
            db.set_progress_handler(lambda: int(monotonic() >= deadline), 1000)
            row = db.execute(_LEDGER_SQL).fetchone()
        if monotonic() >= deadline:
            raise TimeoutError
        if not all(_count(value) for value in row):
            raise ValueError("invalid ledger counters")
        result = {
            "status": "ready", "source_ref": grant.source_ref,
            "scope_ref": f"project:{binding.project_id}",
            "observed_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "scheduler_receipts_basis": _LEDGER_DEFINITIONS["scheduler_receipts"],
            "basis_definitions": dict(_LEDGER_DEFINITIONS),
            **dict(zip(_LEDGER_DEFINITIONS, row, strict=True)),
        }
    except TimeoutError:
        result = _timeout()
    except Exception:
        result = _timeout() if monotonic() >= deadline else failed
    return _envelope(binding, _LEDGER_VIEW, ledger=result)


def read_workflow_facts(binding: Binding, layout: StorageLayout) -> Json:
    """Read the existing authoritative phase and event location after authorization."""
    project = binding.project_id
    if binding.project_root is not None and layout.project_dir(project) != binding.project_root:
        raise Rejection("ACCESS_DENIED", "collaboration:project-root")
    scoped_path(layout.events_file(project), layout.root)
    return project_workflow_facts(project, EventStore(layout).read(project))


def project_workflow_facts(project: str, events) -> Json:
    """Fold validated native workflow events without reopening the source."""
    if not events:
        return _unavailable("PROJECT_NOT_FOUND")
    state = fold_events(events)
    return {
        "status": "ready", "phase": state.phase.value, "revision": state.revision,
        "locations": [f"projects/{project}/events.jsonl:{state.revision}"],
    }


def read_design_wizard(binding: Binding, layout: StorageLayout, version: int, digest: str) -> Json:
    """Read the facts available in an independently authorized native design."""
    if not _count(version, 1) or not _digest(digest):
        return _unavailable("INVALID_DESCRIPTOR")
    kind = ResearchArtifactType.DESIGN
    if binding.project_root is not None and layout.project_dir(binding.project_id) != binding.project_root:
        raise Rejection("ACCESS_DENIED", "collaboration:project-root")
    scoped_path(layout.artifact_file(binding.project_id, kind.value, version), layout.root)
    artifact = ResearchArtifactStore(layout).read(binding.project_id, kind, version)
    if artifact is None:
        return _unavailable("RESOURCE_NOT_FOUND")
    if artifact.content_hash != digest:
        return _unavailable("CONTENT_CHANGED")
    data = artifact.content
    return {"status": "ready", "steps": {
        "1": {key: data[key] for key in _STEP_FIELDS[1] if key in data},
        "2": {key: data[key] for key in (*_STEP_FIELDS[2], "system", "boundaries") if key in data},
    }}


class _Number(str):
    """Original JSON number spelling, preserved separately from JSON strings."""


def _exact_count(value: object) -> int | None:
    if not isinstance(value, _Number):
        return None
    try:
        number = Decimal(value)
        if 0 <= number <= _MAX_COUNT and number == number.to_integral_value():
            return int(number)
    except InvalidOperation:
        pass
    return None


def read_execution_snapshot(
    artifacts: WorkbenchArtifacts, descriptor: Json, *, protected_literals: tuple[bytes, ...] = (),
) -> Json:
    """Reuse the existing F1 artifact reader and require the complete pinned SHA."""
    evidence = read_execution_artifact(artifacts, descriptor, protected_literals=protected_literals)
    if evidence["status"] != "ready":
        return evidence
    return project_execution_snapshot(evidence["body"], evidence["descriptor"])


def read_execution_artifact(
    artifacts: WorkbenchArtifacts, descriptor: Json, *, protected_literals: tuple[bytes, ...] = (),
) -> Json:
    """Load an authorized F1 snapshot for the collaboration source reader."""
    version = descriptor.get("version")
    digest = descriptor.get("sha256")
    if not _count(version, 1) or not _digest(digest):
        return _unavailable("INVALID_DESCRIPTOR")
    try:
        snap = artifacts.read_snapshot("results", version, protected_literals=protected_literals)
    except Rejection:
        return _unavailable("RESULTS_READ_FAILED")
    if snap.version != version or snap.sha256 != digest:
        return _unavailable("CONTENT_CHANGED")
    return {"status": "ready", "descriptor": {"version": version, "sha256": digest}, "body": snap.body}


def project_execution_snapshot(body: bytes, descriptor: Json) -> Json:
    """Project complete results bytes already supplied by an authorized reader."""
    version = descriptor.get("version")
    digest = descriptor.get("sha256")
    if not _count(version, 1) or not _digest(digest):
        return _unavailable("CONTENT_CHANGED")
    source = {"source_ref": "mcp:workbench/results", "version": version, "sha256": digest}
    if len(body) > _MAX_RESULTS_BYTES:
        return _unavailable("CONTENT_TOO_LARGE") | {"source": source}
    if sha256(body).hexdigest() != digest:
        return _unavailable("CONTENT_CHANGED")
    if not body:
        return {"status": "missing", "code": "EMPTY_FILE", "source": source}
    try:
        data = json.loads(
            body.decode("utf-8-sig"), object_pairs_hook=_unique_object,
            parse_int=_Number, parse_float=_Number, parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError):
        return _unavailable("INVALID_RESULTS") | {"source": source}
    if not isinstance(data, dict):
        return _unavailable("INVALID_RESULTS") | {"source": source}

    metrics, flags, issues = {}, {}, {}
    for key in (*_METRICS, *_FLAGS, "phase"):
        item = data.get(key)
        if key in _METRICS:
            value = _exact_count(item)
            raw = str(item)
            target = metrics
        elif key in _FLAGS:
            value = item if type(item) is bool else None
            raw = "true" if item is True else "false"
            target = flags
        else:
            value = item if type(item) is str and item else None
            raw = item
            target = {}
        if value is None:
            issues[key] = {"status": "missing" if key not in data else "invalid", "pointer": f"/{key}"}
        else:
            target[key] = {
                "key": key, "raw": raw, "value": value, "pointer": f"/{key}",
                "version": version, "sha256": digest,
            }
            if key == "phase":
                source["phase"] = target[key]
    present = bool(metrics or flags or "phase" in source)
    return {
        "status": ("partial" if issues else "ready") if present else "missing",
        "source": source, "metrics": metrics, "flags": flags, "issues": issues,
        **_snapshot_basis(data.get("watermark_basis"), metrics),
    }


def _snapshot_basis(value: object, metrics: Json) -> Json:
    if not isinstance(value, dict) or not isinstance(value.get("basis"), dict):
        return {}
    refs = ("project_id", "source_ref", "scope_ref", "run_ref", "generated_at")
    basis = {key: value[key] for key in refs if key in value and type(value[key]) is str and _ref(value[key])}
    basis["ownership_version"] = _exact_count(value.get("ownership_version"))
    basis["basis"] = {key: _exact_count(value["basis"].get(key)) for key in _LEDGER_DEFINITIONS}
    if value.get("basis_definitions") == _LEDGER_DEFINITIONS:
        basis["basis_definitions"] = dict(_LEDGER_DEFINITIONS)
    definitions = value.get("metric_definitions")
    if isinstance(definitions, dict):
        basis["metric_definitions"] = {
            key: definitions[key] for key in metrics
            if definitions.get(key) in _LEDGER_DEFINITIONS.values()
        }
    basis["metrics"] = {key: row["value"] for key, row in metrics.items()}
    return {"watermark_basis": basis}


def compare_execution_sources(
    snapshot_basis: Json | None, watermark: Json | None,
    metric_definitions: Json | None = None, *, history_continuous: bool = False,
) -> Json:
    """Compare observations only when producer and ledger identify the same basis.

    Optional snapshot metrics are compared only against their explicitly declared
    ledger definitions. Continuity must come from trusted ledger history.
    """
    baseline = snapshot_basis or {}
    observed = watermark or {}
    if observed.get("view") == _LEDGER_VIEW:
        observed = (observed.get("ledger") or {}) | {
            key: observed.get(key) for key in ("project_id", "ownership_version")
        }
    refs = ("source_ref", "scope_ref", "run_ref")
    before = baseline.get("basis")
    after = {key: observed.get(key) for key in _LEDGER_DEFINITIONS}
    has_watermark = observed.get("status") == "ready" and all(_count(value) for value in after.values())
    result = {
        "state": "unverified",
        "source_refs": {
            "baseline": {key: baseline[key] for key in (*refs, "generated_at") if key in baseline},
            "observed": {key: observed[key] for key in (*refs, "observed_at") if key in observed},
        },
        "baseline": before,
        "observed": after if has_watermark else None,
        "conflicts": [],
    }
    if (
        not has_watermark or not isinstance(before, dict)
        or not _ref(baseline.get("source_ref")) or not _ref(baseline.get("scope_ref"))
        or any(baseline.get(key) != observed.get(key) for key in refs)
        or baseline.get("project_id") != observed.get("project_id")
        or not _ref(baseline.get("project_id"))
        or not _count(baseline.get("ownership_version"), 1)
        or not _count(observed.get("ownership_version"), 1)
        or baseline["ownership_version"] != observed["ownership_version"]
        or baseline.get("basis_definitions") != _LEDGER_DEFINITIONS
        or observed.get("basis_definitions") != _LEDGER_DEFINITIONS
        or any(not _count(before.get(key)) or not _count(value) for key, value in after.items())
    ):
        return result

    differences = [
        {"key": key, "baseline": before[key], "observed": value}
        for key, value in after.items() if value != before[key]
    ]
    if observed.get("history_reset") is True or any(row["observed"] < row["baseline"] for row in differences):
        return result | {"state": "inconsistent", "conflicts": differences}
    if differences:
        return result | {"state": "stale" if history_continuous is True else "unverified"}
    definitions = metric_definitions if metric_definitions is not None else baseline.get("metric_definitions")
    values = baseline.get("metrics") or {}
    conflicts = []
    for name, definition in (definitions or {}).items():
        key = next((key for key, basis in _LEDGER_DEFINITIONS.items() if basis == definition), None)
        value = values.get(name)
        if key is not None and _count(value) and value != after[key]:
            conflicts.append({"key": name, "baseline": value, "observed": after[key]})
    return result | {"state": "inconsistent" if conflicts else "at_watermark", "conflicts": conflicts}


def verify_freeze(record: Json | None, approved_config: Json | None, current_version: Json | None) -> Json:
    """Verify independent, trusted readbacks of the freeze, approval and current version."""
    if record is None:
        return {"state": "pending", "code": "FREEZE_RECEIPT_MISSING"}
    scoped = ("project_id", "ownership_version", "run_id", "task_ref")
    version = record.get("version")
    if (
        not _ref(record.get("project_id")) or not _count(record.get("ownership_version"), 1)
        or not any(_ref(record.get(key)) for key in ("run_id", "task_ref"))
        or not _count(version, 1)
    ):
        return {"state": "pending", "code": "FREEZE_FIELDS_MISSING"}
    compared = (*scoped, "version", "actor", "approval_ref", "parent_version", "content_hash", "approved_hash")
    required = ("actor", "approval_ref", "content_hash", "approved_hash")
    if approved_config is None or any(
        not data.get(key) for key in required for data in (record, approved_config)
    ):
        return {"state": "pending", "code": "APPROVAL_MISSING"}
    if (not _count(approved_config.get("ownership_version"), 1)
            or any(record.get(key) != approved_config.get(key) for key in scoped)):
        return {"state": "mismatch", "code": "FREEZE_SCOPE_MISMATCH"}
    if not isinstance(record.get("content"), bytes) or not _ref(record.get("receipt_ref")):
        return {"state": "pending", "code": "FREEZE_RECEIPT_MISSING"}
    if (
        any(record.get(key) != approved_config.get(key) for key in compared)
        or not _count(approved_config.get("version"), 1)
        or not _ref(record["actor"]) or not _ref(record["approval_ref"])
        or not _digest(record["approved_hash"])
        or sha256(record["content"]).hexdigest() != record["content_hash"]
        or (
            record.get("parent_version") is not None
            and (not _count(record["parent_version"], 1) or record["parent_version"] >= version
                 or not _count(approved_config["parent_version"], 1))
        )
    ):
        return {"state": "mismatch", "code": "FREEZE_APPROVAL_MISMATCH"}

    verified = {"version": version, "receipt_ref": record["receipt_ref"]}
    if current_version is None or not _count(current_version.get("version"), 1):
        return {"state": "pending", "code": "CURRENT_VERSION_UNVERIFIED", **verified}
    if (not _count(current_version.get("ownership_version"), 1)
            or any(record.get(key) != current_version.get(key) for key in scoped)):
        return {"state": "mismatch", "code": "FREEZE_SCOPE_MISMATCH"}
    current = current_version["version"]
    if not _digest(current_version.get("content_hash")):
        return {"state": "pending", "code": "CURRENT_VERSION_UNVERIFIED", **verified}
    if current > version:
        return {"state": "historical", **verified}
    if current == version and current_version["content_hash"] == record["content_hash"]:
        return {"state": "current", **verified}
    return {"state": "mismatch", "code": "FREEZE_VERSION_MISMATCH"}


def _valid_receipt(raw: object, request_id: str, capability: str) -> bool:
    return (
        isinstance(raw, dict)
        and raw.get("status") == "succeeded"
        and type(raw.get("schema_version")) is int and raw["schema_version"] == 1
        and raw.get("request_id") == request_id
        and raw.get("capability_id") == capability
        and all(type(raw.get(key)) is int and raw[key] == 0 for key in _COUNTERS)
        and isinstance(raw.get("result"), dict)
    )


async def _request(reader: Read, binding: Binding, deadline: float) -> tuple[str, Json]:
    request_id = str(uuid4())
    if monotonic() >= deadline:
        raise TimeoutError
    result = await reader(binding, request_id, deadline)
    if monotonic() >= deadline:
        raise TimeoutError
    return request_id, result


def _discard(task: asyncio.Task) -> None:
    if not task.cancelled():
        task.exception()


def _abandon(task: asyncio.Task) -> None:
    task.cancel()
    task.add_done_callback(_discard)


async def _identity(reader: Read, binding: Binding, deadline: float) -> Json | None:
    task = asyncio.create_task(_request(reader, binding, deadline))
    try:
        done, _ = await asyncio.wait({task}, timeout=max(0, deadline - monotonic()))
        if not done:
            raise TimeoutError
        request_id, raw = task.result()
    finally:
        if not task.done():
            _abandon(task)
    if not _valid_receipt(raw, request_id, _PROJECT_READ):
        return None
    data = raw["result"]
    ref = f"workflow:project/{binding.project_id}/v{binding.ownership_version}"
    if data.get("resource_ref") != ref or not _count(data.get("version"), 1):
        return None
    if data["version"] != binding.ownership_version:
        return None
    # Keep only the verified claims required by the publication authority.
    return {
        "request_id": request_id, "capability_id": _PROJECT_READ,
        "resource_ref": ref, "version": binding.ownership_version, "status": "succeeded",
        **{key: raw[key] for key in _COUNTERS},
    }


async def _read_source(name: str, source: RegisteredRead, binding: Binding, deadline: float) -> Json:
    request_id, raw = await _request(source.read, binding, deadline)
    if not _valid_receipt(raw, request_id, source.capability_id):
        return _unavailable()
    data = raw["result"]
    if not _same_identity(data, binding):
        return _denied()
    if (
        data.get("resource_ref") != source.source_ref or not _ref(source.source_ref)
        or not _count(data.get("version"), 1) or data["version"] != source.version
        or not isinstance(data.get("projection"), dict)
    ):
        return _unavailable()
    projection = _project_source(name, source, binding, data["projection"])
    if monotonic() >= deadline:
        raise TimeoutError
    return projection


def _project_source(name: str, source: RegisteredRead, binding: Binding, projection: Json) -> Json:
    status = projection.get("status")
    if status == "timeout":
        return _timeout()
    if status == "unavailable":
        code = projection.get("code")
        if code in ("CONTENT_CHANGED", "CONTENT_TOO_LARGE", "PROJECT_NOT_FOUND", "RESOURCE_NOT_FOUND"):
            return _unavailable(code)
        return _unavailable()
    if status == "missing" or (status == "empty" and name == "receipt"):
        return {"status": status}
    if name == "phase" and status == "ready":
        phase, revision = projection.get("phase"), projection.get("revision")
        if not isinstance(phase, str) or phase not in WorkflowPhase._value2member_map_ or not _count(revision, 1):
            return _unavailable()
        return {
            "status": "ready", "phase": phase, "revision": revision,
            "locations": [f"projects/{binding.project_id}/events.jsonl:{revision}"],
            "source_ref": source.source_ref,
        }
    if name == "results" and status == "ready":
        return _project_results(projection, source, binding)
    if name == "wizard" and status == "ready":
        return _project_wizard(projection, source)
    if name == "freeze" and status == "ready":
        evidence = [projection.get(key) for key in ("record", "approved_config", "current_version")]
        if any(item is not None and (not isinstance(item, dict) or not _same_identity(item, binding)) for item in evidence):
            return _denied()
        verified = verify_freeze(*evidence)
        return {"status": "ready", "verification": verified}
    if name == "scan" and status in ("ready", "partial"):
        return _project_scan(projection, source)
    if name == "receipt" and isinstance(status, str) and (status in ("ready", "partial") or status in _RSI_RECEIPTS):
        return _project_receipt(projection, source)
    if name == "confirmation" and status == "ready":
        fields = ("scan_ref", "decision_ref")
        revision = projection.get("revision")
        if not _count(revision, 1) or not all(_ref(projection.get(key)) for key in fields):
            return {"status": "missing"}
        return {
            "status": "ready", "revision": revision, "source_ref": source.source_ref,
            **{key: projection[key] for key in fields},
        }
    return _unavailable()


def _project_results(projection: Json, source: RegisteredRead, binding: Binding) -> Json:
    """Validate the versioned descriptor and project the complete source bytes."""
    body, descriptor = projection.get("body"), projection.get("descriptor")
    if (
        source.source_ref != "mcp:workbench/results" or not isinstance(body, bytes)
        or not isinstance(descriptor, dict) or descriptor.get("version") != source.version
    ):
        return _unavailable()
    result = project_execution_snapshot(body, descriptor)
    basis = result.get("watermark_basis")
    if basis is not None and (
        ("project_id" in basis and basis["project_id"] != binding.project_id)
        or (basis["ownership_version"] is not None and basis["ownership_version"] != binding.ownership_version)
    ):
        return _denied()
    return result


def _project_wizard(projection: Json, source: RegisteredRead) -> Json:
    steps = projection.get("steps")
    if not isinstance(steps, dict):
        return _unavailable()
    result = {}
    for step, keys in _STEP_FIELDS.items():
        data = steps.get(str(step))
        if isinstance(data, dict):
            optional = ("system", "boundaries") if step == 2 else ()
            facts = {key: data[key] for key in (*keys, *optional) if key in data and data[key] is not None}
            missing = [key for key in keys if key not in facts]
            status = "missing" if not facts else "partial" if missing else "ready"
            result[step] = {
                "status": status, "facts": facts, "missing_fields": missing,
                "source_ref": source.source_ref, "version": source.version,
            }
    return {"status": "ready", "steps": result}


def _fit_rows(result: Json, key: str, rows: list[Json], *, complete: bool) -> Json:
    result[key] = []
    for row in rows[:_MAX_ROWS]:
        candidate = result | {key: [*result[key], row]}
        if len(json.dumps(candidate, ensure_ascii=False, allow_nan=False).encode("utf-8")) > _MAX_PROJECTION_BYTES:
            break
        result = candidate
    if len(result[key]) != len(rows):
        complete = False
        result["coverage"] = {"complete": False}
    if not complete:
        result["status"] = "partial"
    elif not rows:
        result["status"] = "empty"
    if len(json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")) > _MAX_PROJECTION_BYTES:
        return _unavailable("PROJECTION_TOO_LARGE")
    return result


def _project_scan(data: Json, source: RegisteredRead) -> Json:
    candidates, skipped, coverage = (data.get(key) for key in ("candidates", "skipped", "coverage"))
    if (
        not _ref(data.get("scan_ref")) or not _count(data.get("source_version"), 1)
        or data["source_version"] != source.version or not isinstance(candidates, list)
        or not isinstance(skipped, list) or not all(_ref(item) for item in skipped)
        or not isinstance(coverage, dict) or type(coverage.get("complete")) is not bool
    ):
        return _unavailable()
    fields = ("candidate_id", "type", "version", "evidence_refs", "scope", "target")
    rows = []
    for row in candidates[:_MAX_ROWS]:
        if (
            not isinstance(row, dict) or not all(key in row for key in fields)
            or row["type"] not in ("engineering", "knowledge", "orchestration")
            or not _ref(row["candidate_id"]) or not _count(row["version"], 1)
            or not _ref(row["target"]) or not isinstance(row["evidence_refs"], list)
            or not row["evidence_refs"] or not all(_ref(ref) for ref in row["evidence_refs"])
            or (row["type"] == "orchestration" and (
                not _ref(row.get("run_ref")) or not _ref(row.get("eligibility_ref"))
            ))
        ):
            return _unavailable()
        rows.append({key: row[key] for key in (*fields, "run_ref", "eligibility_ref") if key in row})
    cursor = data.get("next_cursor")
    if cursor is not None and not _digest(cursor):
        return _unavailable()
    complete = coverage["complete"] and not skipped and data["status"] == "ready"
    result = {
        "status": "ready", "scan_ref": data["scan_ref"], "source_version": source.version,
        "coverage": {"complete": complete}, "skipped": skipped, "next_cursor": cursor,
    }
    if len(candidates) > len(rows) or (cursor is not None and not rows):
        result["coverage"] = {"complete": False}
        complete = False
    fitted = _fit_rows(result, "candidates", rows, complete=complete)
    if len(fitted.get("candidates", [])) < len(candidates):
        # A provider cursor would skip rows we just omitted.
        if "next_cursor" in fitted:
            fitted["next_cursor"] = None
    return fitted


def _project_receipt(data: Json, source: RegisteredRead) -> Json:
    if data.get("version") != source.version or not _count(data.get("version"), 1):
        return _unavailable()
    receipt_ref = data.get("receipt_ref", source.source_ref)
    if not _ref(data.get("target")) or not _ref(receipt_ref):
        return {"status": "missing"}
    state = data.get("state", data["status"])
    if not isinstance(state, str) or state not in _RSI_RECEIPTS:
        return {"status": "missing"}
    required = _RSI_RECEIPTS[state]
    if required is not None and not _ref(data.get(required)):
        return {"status": "missing"}
    return {
        "status": "partial" if data["status"] == "partial" else "ready",
        "state": state, "target": data["target"],
        "version": data["version"], "receipt_ref": receipt_ref,
        **{
            key: data[key] for key in ("acceptance_ref", "publication_ref", "rollback_ref")
            if _ref(data.get(key))
        },
    }


def _rsi_reader_registered(source: RegisteredRead | None) -> bool:
    return (
        source is not None and _digest(source.handle) and _ref(source.source_ref)
        and _ref(source.capability_id) and _count(source.version, 1) and callable(source.read)
        and (source.cursor is None or _digest(source.cursor))
    )


def _select_view(command: Json, readers: dict[str, RegisteredRead]) -> tuple[str, str] | None:
    if not isinstance(command, dict):
        return None
    if command == {"name": "status"}:
        return "collaboration", "summary"
    if command == {"name": "status", "view": _LEDGER_VIEW}:
        return _LEDGER_VIEW, "ledger"
    for name in ("scan", "receipt"):
        view = "collaboration." + name
        source = readers.get(name)
        keys = {"name", "view", "handle"}
        cursor = command.get("cursor")
        valid_keys = set(command) == keys or (
            name == "scan" and set(command) == keys | {"cursor"} and _digest(cursor)
        )
        if (
            valid_keys and command["name"] == "status"
            and command["view"] == view and _digest(command["handle"])
            and _rsi_reader_registered(source) and command["handle"] == source.handle
            and cursor == source.cursor
        ):
            return view, name
    return None


def _task_result(task: asyncio.Task) -> Json:
    try:
        return task.result()
    except TimeoutError:
        return _timeout()
    except (Exception, asyncio.CancelledError):
        return _unavailable()


async def _read_ledger(binding: Binding, deadline: float) -> Json:
    reply = await asyncio.to_thread(read_execution_watermark, binding, deadline=deadline)
    if monotonic() >= deadline:
        raise TimeoutError
    return reply["ledger"]


async def _read_sources(
    names: tuple[str, ...], readers: dict[str, RegisteredRead], binding: Binding, deadline: float,
) -> dict[str, Json]:
    tasks = {}
    result = {name: {"status": "unbound"} for name in names}
    for name in names:
        if name == "ledger":
            if binding.ledger is not None:
                tasks[name] = asyncio.create_task(_read_ledger(binding, deadline))
        elif name in readers:
            tasks[name] = asyncio.create_task(_read_source(name, readers[name], binding, deadline))
    if not tasks:
        return result
    try:
        done, _ = await asyncio.wait(tasks.values(), timeout=max(0, deadline - monotonic()))
        for name, task in tasks.items():
            result[name] = _task_result(task) if task in done else _timeout()
        return result
    finally:
        for task in tasks.values():
            if not task.done():
                _abandon(task)


def _summary(binding: Binding, identity: Json, data: dict[str, Json], readers: dict[str, RegisteredRead]) -> Json:
    verified = {"resource_ref": identity["resource_ref"], "version": identity["version"]}
    wizard = [{"step": 0, "status": "ready", "facts": {
        "project_id": binding.project_id, "ownership_version": binding.ownership_version, **verified,
    }}]
    step_source = data["wizard"]
    for step in _STEP_FIELDS:
        if step_source["status"] == "ready":
            fallback = {"status": "missing"}
        else:
            fallback = {key: value for key, value in step_source.items() if key in ("status", "code")}
        wizard.append({"step": step, **step_source.get("steps", {}).get(step, fallback)})
    return {
        "identity": verified, "wizard": wizard, "freeze": data["freeze"],
        "run": {
            "phase": data["phase"], "results": data["results"], "flow": {"status": "unbound"},
            "ledger": {"status": "ready" if binding.ledger is not None else "unbound"},
        },
        "rsi": {
            name: (
                {"status": "ready", "readiness": "bound"}
                if _rsi_reader_registered(readers.get(name))
                else {"status": "unbound", "readiness": "contract_only"}
            )
            for name in ("scan", "receipt")
        } | {"confirmation": data["confirmation"]},
    }


async def read_collaboration(
    binding: Binding | None, request_id: str, *,
    verify_identity: Read, hold_publication: PublicationGuard | None,
    readers: dict[str, RegisteredRead] | None = None,
    command: Json | None = None, started_at: float | None = None,
    publish: Callable[[Json], None] | None = None,
) -> Json:
    """Run one Host interaction. Callbacks take a monotonic absolute deadline.

    Readers are asynchronous and must honor cancellation. The synchronous
    publication guard must cover the authority's binding instance, session,
    generation and interaction ID through the public reply handoff. A Host
    publishing to a separate transport can pass its synchronous handoff as
    `publish`, which is called under the guard.
    """
    if (
        binding is None or hold_publication is None or not _ref(request_id)
        or not _ref(binding.session_id) or not _count(binding.generation)
        or not isinstance(binding.project_id, str) or not PROJECT_ID.fullmatch(binding.project_id)
        or binding.project_id.endswith(".") or not _count(binding.ownership_version, 1)
    ):
        return _denied()
    readers = dict(readers or {})
    selection = _select_view({"name": "status"} if command is None else command, readers)
    if selection is None:
        return _denied()
    view, requested = selection
    now = monotonic()
    start = now if started_at is None else started_at
    if not math.isfinite(start) or start > now:
        return _denied()
    hard_deadline = start + _TOTAL_SECONDS

    try:
        first = await _identity(verify_identity, binding, start + _IDENTITY_SECONDS)
        if first is None:
            return _denied()
        names = _SUMMARY_SOURCES if requested == "summary" else (requested,)
        sources = await _read_sources(names, readers, binding, start + _SOURCE_SECONDS)
        if any(result["status"] == "denied" for result in sources.values()):
            return _denied()
        final = await _identity(verify_identity, binding, hard_deadline)
        if final is None:
            return _denied()
        with hold_publication(binding, request_id, final) as authorized:
            if authorized is not True:
                return _denied()
            if monotonic() >= hard_deadline:
                return _timeout("IDENTITY_TIMEOUT")
            payload = (
                _summary(binding, final, sources, readers)
                if requested == "summary" else {requested: sources[requested]}
            )
            if monotonic() >= hard_deadline:
                return _timeout("IDENTITY_TIMEOUT")
            reply = _envelope(binding, view, **payload)
            if publish is not None:
                publish(reply)
            return reply
    except TimeoutError:
        return _timeout("IDENTITY_TIMEOUT")
    except Exception:
        return _denied()
