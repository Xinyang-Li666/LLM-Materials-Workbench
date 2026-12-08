"""Offline project reads and versioned, owner-controlled report updates."""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from llm_materials.knowledge.contracts import canonical_sha256
from llm_materials.storage.layout import StorageLayout
from llm_materials.workflow.artifacts import (
    ArtifactConflictError,
    ResearchArtifactStore,
    ResearchArtifactType,
)
from llm_materials.workflow.research_context import ResearchContextService

from ..ownership.service import ResolveReceipt
from . import (
    ACTION_FIELDS,
    Action,
    CallContext,
    Capability,
    Json,
    ProjectAccess,
    Rejection,
    WriteAuthority,
    atomic_json,
    atomic_write,
    read_json,
    receipt,
    require_digest,
    require_fields,
    require_id,
    require_ref,
    require_version,
    scoped_path,
)
from .scicrucible_tools import CAPABILITIES as SCICRUCIBLE_CAPABILITIES

DISCOVER = "materials.capability.discover"
READ = "materials.project.read"
PREFLIGHT = "materials.project.preflight"
LOOKUP = "materials.operation.lookup"
SAVE = "materials.report.save_candidate"
UPDATE = "materials.report.update_stable"
CAPABILITIES = {
    DISCOVER: Capability("project", "discover"),
    READ: Capability("project", "project:read"),
    PREFLIGHT: Capability("project", "project:preflight"),
    LOOKUP: Capability("project", "operation:read"),
    SAVE: Capability("report", "report:save", write=True),
    UPDATE: Capability("report", "report:update", write=True),
}
CAPABILITY_CONTRACT = "harness/contracts/mcp-tool-contracts.md#能力登记与上线证据"

ReadResource = Callable[[ResolveReceipt, str, Json, int | None], tuple[str, int] | None]
LookupResource = Callable[[ResolveReceipt, str, str, str, str | None], str | None]
CheckResource = Callable[[ResolveReceipt, Json], tuple[str, bool, list[Json]]]


class RegisteredArtifactReader:
    """Resolve versioned workflow artifacts through the existing public readers."""

    def __init__(self, layout: StorageLayout, refs: dict[str, tuple[str, ResearchArtifactType]]):
        self.layout = layout
        self.store = ResearchArtifactStore(layout)
        self.contexts = ResearchContextService(layout, self.store)
        self.refs = refs

    def __call__(self, binding: ResolveReceipt, view: str, scope: Json, version: int | None):
        if view != "artifact":
            return None
        require_fields(scope, {"artifact_ref"})
        ref = require_ref(scope["artifact_ref"], "project:artifact-ref")
        project_id = binding["project_id"]
        registered = self.refs.get(ref)
        if registered is None:
            return None
        if registered[0] != project_id:
            raise Rejection("ACCESS_DENIED", "project:artifact-binding")
        root = Path(binding["authoritative_project_root"])
        if self.layout.project_dir(project_id) != root:
            raise Rejection("NON_AUTHORITATIVE_ROOT", "project:workflow-layout")
        kind = registered[1]
        scoped_path(root / "artifacts" / kind.value, root)
        selected = version if version is not None else self.store.next_version(project_id, kind) - 1
        if selected == 0:
            return None
        scoped_path(self.layout.artifact_file(project_id, kind.value, selected), root)
        artifact = (
            self.contexts.read(project_id, selected)
            if kind == ResearchArtifactType.RESEARCH_CONTEXT
            else self.store.read(project_id, kind, selected)
        )
        return (ref, artifact.version) if artifact is not None else None


@dataclass(frozen=True)
class ReportBinding:
    stable_path: Path
    version_directory: Path
    stable_ref: str
    # Server-side stores resolve project-scoped, immutable refs and verify
    # independence/acceptance and owner arbitration against the candidate.
    read_frozen: Callable[[ResolveReceipt, str], bytes | None]
    verify_acceptance: Callable[[ResolveReceipt, CallContext, Json, Json], None]

    def paths(self, binding: ResolveReceipt) -> tuple[Path, Path]:
        root = Path(binding["authoritative_project_root"])
        stable = scoped_path(self.stable_path, root)
        versions = scoped_path(self.version_directory, root)
        if (
            root in (stable, versions)
            or stable.is_relative_to(versions)
            or versions.is_relative_to(stable)
        ):
            raise Rejection("ACCESS_DENIED", "report:path-binding")
        return stable, versions


class ProjectReportTools:
    def __init__(
        self,
        access: ProjectAccess,
        *,
        writes: WriteAuthority | None = None,
        reports: dict[tuple[str, str], ReportBinding] | None = None,
        read_resource: ReadResource | None = None,
        check_resource: CheckResource | None = None,
        lookup_resource: LookupResource | None = None,
        disclose_identity_paths: bool = False,
    ) -> None:
        self.access = access
        self.writes = writes
        self.reports = reports or {}
        self.read_resource = read_resource
        self.check_resource = check_resource
        self.lookup_resource = lookup_resource
        self.disclose_identity_paths = disclose_identity_paths

    def call(self, request: Json, context: CallContext) -> Json:
        try:
            binding, deadline = self.access.authorize(request, context, CAPABILITIES)
            capability = request["capability_id"]
            data = request["input"]
            report = self.reports.get((binding["workspace_id"], binding["project_id"]))
            if capability == DISCOVER:
                return receipt(request, result=self._discover(data, context))
            if capability == READ:
                result = self._read(data, binding, report)
                return receipt(request, result=result, native_ref=result["resource_ref"])
            if capability == PREFLIGHT:
                return receipt(request, result=self._preflight(data, binding, report))
            if capability == LOOKUP:
                return self._lookup(request, context, binding, report)
            if self.writes is None or report is None:
                raise Rejection("CAPABILITY_UNAVAILABLE", "report:binding")
            return self._write(request, context, binding, report, deadline)
        except Rejection as exc:
            return receipt(request, status=exc.status, error=exc.error)
        except (ArtifactConflictError, KeyError, OSError, ValueError):
            return receipt(
                request,
                status="failed",
                error=Rejection("EVIDENCE_UNAVAILABLE", "project:original-evidence").error,
            )

    @staticmethod
    def _discover(data: Json, context: CallContext) -> Json:
        groups = data.get("groups")
        if not isinstance(groups, list) or any(not isinstance(group, str) for group in groups):
            raise Rejection("INVALID_PARAMETER", "discovery:groups")
        require_fields(data, {"groups"})
        return {
            "capabilities": [
                {
                    "capability_id": name,
                    "contract_version": 1,
                    "tool_name": None,
                    "tool_version": None,
                    "availability": "candidate",
                    "evidence_ref": (
                        "docs/superpowers/specs/2026-11-16-scicrucible-integration-design.md#52-调用方式"
                        if name.rsplit(".", 1)[-1]
                        in {"probe", "expand", "prepare_calculation", "stage_calculation"}
                        else CAPABILITY_CONTRACT
                    ),
                }
                for name, spec in {**CAPABILITIES, **SCICRUCIBLE_CAPABILITIES}.items()
                if spec.group in groups and spec.visible(context)
            ]
        }

    def _read(self, data: Json, binding: ResolveReceipt, report: ReportBinding | None) -> Json:
        require_fields(data, {"view", "query_scope"}, {"version"})
        view, scope = data["view"], data["query_scope"]
        if view not in ("identity", "status", "artifact", "receipt") or not isinstance(scope, dict):
            raise Rejection("INVALID_PARAMETER", "project:read-scope")
        version = require_version(data["version"], "project:version") if "version" in data else None
        if view == "identity":
            require_fields(scope, set())
            if version is None or version == binding["binding_version"]:
                ref = require_ref(binding["binding_ref"], "identity:binding-ref")
                result = {"resource_ref": ref, "version": binding["binding_version"]}
                # P0-02 requires the original absolute paths in binding. Include
                # the optional object only under host-authorized path disclosure.
                if self.disclose_identity_paths:
                    result["binding"] = binding
                return result
        else:
            if report is not None and view == "artifact" and scope.keys() == {"artifact_ref"}:
                ref = require_ref(scope["artifact_ref"], "project:artifact-ref")
                if ref == report.stable_ref or ref.startswith("mcp:report/"):
                    found = self._read_report(binding, report, ref, version)
                    if found is not None:
                        return found
            if self.read_resource is not None:
                found = self.read_resource(binding, view, scope, version)
                if found is not None:
                    ref, resource_version = found
                    return {
                        "resource_ref": require_ref(ref, "project:resource-ref"),
                        "version": require_version(resource_version, "project:resource-version"),
                    }
        raise Rejection("RESOURCE_NOT_FOUND", "project:resource")

    @staticmethod
    def _read_report(
        binding: ResolveReceipt, report: ReportBinding, ref: str, version: int | None
    ) -> Json | None:
        stable, directory = report.paths(binding)
        records = _records(directory, binding)
        stable_ref = ref == report.stable_ref
        if stable_ref:
            current, _ = _current(stable, records)
            if current and version in (None, current):
                return {"resource_ref": ref, "version": current}
            if version is None:
                return None
        for row in records:
            matches_ref = (
                row["capability_id"] == UPDATE if stable_ref else row["artifact_ref"] == ref
            )
            if (
                matches_ref
                and version in (None, row["version"])
                and (row["committed"] or _replacement_confirmed(row, _file_hash(stable)))
            ):
                return {"resource_ref": row["artifact_ref"], "version": row["version"]}
        return None

    def _preflight(self, data: Json, binding: ResolveReceipt, report: ReportBinding | None) -> Json:
        kind = data.get("check")
        require_fields(
            data, {"check", "query_scope"} | ({"exchange"} if kind == "import" else set())
        )
        if kind not in ("path", "parameters", "import") or not isinstance(
            data["query_scope"], dict
        ):
            raise Rejection("INVALID_PARAMETER", "project:preflight")
        if kind == "import":
            exchange = data["exchange"]
            fields = {
                "namespace",
                "source_id",
                "source_version",
                "license_ref",
                "target_baseline_ref",
                "content_hash",
                "artifact_ref",
            }
            if not isinstance(exchange, dict):
                raise Rejection("INVALID_PARAMETER", "project:exchange")
            require_fields(exchange, fields)
            for field in fields - {"source_version", "content_hash"}:
                require_ref(exchange[field], "project:exchange-reference")
            require_version(exchange["source_version"], "project:source-version")
            require_digest(exchange["content_hash"], "project:exchange-content-hash")
        if (
            kind == "path"
            and report is not None
            and data["query_scope"] == {"path_ref": report.stable_ref}
        ):
            stable, _ = report.paths(binding)
            allowed = stable.parent.is_dir() and (not stable.exists() or stable.is_file())
            ref = "mcp:preflight/" + canonical_sha256(
                [binding["binding_ref"], report.stable_ref, allowed]
            )
            issues = [] if allowed else [{"code": "EVIDENCE_UNAVAILABLE"}]
        elif self.check_resource is not None:
            ref, allowed, issues = self.check_resource(binding, data)
        else:
            raise Rejection("EVIDENCE_UNAVAILABLE", "project:preflight-source", status="failed")
        return {
            "preflight_ref": require_ref(ref, "project:preflight-ref"),
            "can_proceed": allowed,
            "issues": issues,
        }

    def _lookup(
        self,
        request: Json,
        context: CallContext,
        binding: ResolveReceipt,
        report: ReportBinding | None,
    ) -> Json:
        data = request["input"]
        require_fields(data, {"subject_capability_id", "key_kind", "key"}, {"attempt_id"})
        subject = require_id(data["subject_capability_id"], "operation:subject")
        spec = (CAPABILITIES | SCICRUCIBLE_CAPABILITIES).get(subject)
        if spec is None or not spec.visible(context):
            raise Rejection("ACCESS_DENIED", "operation:subject-scope")
        kind = data["key_kind"]
        if kind not in ("request_id", "action_id", "attempt_id", "receipt_ref"):
            raise Rejection("INVALID_PARAMETER", "operation:key-kind")
        key = require_ref(data["key"], "operation:key")
        attempt = (
            require_id(data["attempt_id"], "operation:attempt") if "attempt_id" in data else None
        )
        ref = None
        if report is not None and subject in {SAVE, UPDATE}:
            stable, directory = report.paths(binding)
            for row in _records(directory, binding):
                field = "native_receipt_ref" if kind == "receipt_ref" else kind
                if row["capability_id"] == subject and row.get(field) == key:
                    if row["committed"] or _replacement_confirmed(row, _file_hash(stable)):
                        ref = row["native_receipt_ref"]
                    break
        elif self.lookup_resource is not None:
            ref = self.lookup_resource(binding, subject, kind, key, attempt)
        if ref is not None:
            ref = require_ref(ref, "operation:original-receipt")
            return receipt(
                request,
                result={"subject_status": "known", "original_receipt_ref": ref},
                native_ref=ref,
            )
        return receipt(
            request,
            status="unknown",
            result={"subject_status": "pending_reconciliation", "original_receipt_ref": None},
            error=Rejection("RECONCILIATION_REQUIRED", "operation:original-source").error,
        )

    def _write(
        self,
        request: Json,
        context: CallContext,
        binding: ResolveReceipt,
        report: ReportBinding,
        deadline: datetime,
    ) -> Json:
        data = request["input"]
        capability = request["capability_id"]
        action = Action.read(data)
        version = require_version(data.get("frozen_version"), "report:frozen-version")
        frozen_hash = require_digest(data.get("frozen_hash"), "report:frozen-hash")
        fields = ACTION_FIELDS | {"frozen_version", "frozen_hash"}
        if capability == SAVE:
            require_fields(data, fields | {"body_ref", "source_refs"})
        else:
            require_fields(
                data,
                fields
                | {"candidate_ref", "expected_current_version", "review_ref", "arbitration_ref"},
            )
        with self.writes.hold(binding, context):
            self.access.check_deadline(deadline)
            stable, directory = report.paths(binding)
            records = _records(directory, binding)
            prior = next((row for row in records if row["action_id"] == action.action_id), None)
            if prior is not None:
                return self._replay(
                    request,
                    action,
                    prior,
                    stable,
                    directory,
                    records,
                    binding,
                    context,
                    deadline,
                )
            action.verify_digest()
            self.writes.verify_decision(request, context, binding)
            row = self._row(request, binding, report, version, frozen_hash)
            if capability == UPDATE:
                candidate, before_hash = self._update_input(
                    data,
                    version,
                    frozen_hash,
                    records,
                    report,
                    binding,
                    context,
                    stable,
                )
                row["before_hash"] = before_hash
            else:
                if any(r["capability_id"] == SAVE and r["version"] == version for r in records):
                    raise Rejection("ACTION_CONFLICT", "report:candidate-version")
                candidate = self._candidate(data, binding, report)
            row["body"] = candidate["body"]
            row["source_refs"] = candidate["source_refs"]
            row["body_ref"] = candidate["body_ref"]
            if capability == UPDATE:
                row["acceptance"] = {
                    field: data[field]
                    for field in (
                        "candidate_ref",
                        "expected_current_version",
                        "review_ref",
                        "arbitration_ref",
                    )
                }
            self.access.check_deadline(deadline)
            return self._persist(request, row, stable, directory)

    @staticmethod
    def _candidate(data: Json, binding: ResolveReceipt, report: ReportBinding) -> Json:
        body_ref = require_ref(data["body_ref"], "report:body")
        source_refs = data["source_refs"]
        if not isinstance(source_refs, list):
            raise Rejection("INVALID_PARAMETER", "report:source-refs")
        body = report.read_frozen(binding, body_ref)
        if body is None:
            raise Rejection("RESOURCE_NOT_FOUND", "report:frozen-body")
        if hashlib.sha256(body).hexdigest() != data["frozen_hash"]:
            raise Rejection("DIGEST_MISMATCH", "report:frozen-body")
        for source in source_refs:
            if report.read_frozen(binding, require_ref(source, "report:source")) is None:
                raise Rejection("EVIDENCE_UNAVAILABLE", "report:source")
        return {"body": body.decode("utf-8"), "body_ref": body_ref, "source_refs": source_refs}

    @staticmethod
    def _update_input(data, version, frozen_hash, records, report, binding, context, stable):
        expected = require_version(
            data["expected_current_version"], "report:current-version", minimum=0
        )
        if any(row["capability_id"] == UPDATE and not row["committed"] for row in records):
            raise Rejection(
                "RECONCILIATION_REQUIRED", "report:pending-replacement", status="unknown"
            )
        current, before_hash = _current(stable, records)
        if expected != current or version <= current:
            raise Rejection("STATE_VERSION_MISMATCH", "report:current-version")
        candidate_ref = require_ref(data["candidate_ref"], "report:candidate")
        candidate = next(
            (
                row
                for row in records
                if row["capability_id"] == SAVE and row["artifact_ref"] == candidate_ref
            ),
            None,
        )
        if candidate is None:
            raise Rejection("RESOURCE_NOT_FOUND", "report:candidate")
        if candidate["version"] != version or candidate["frozen_hash"] != frozen_hash:
            raise Rejection("DIGEST_MISMATCH", "report:candidate")
        require_ref(data["review_ref"], "report:review")
        require_ref(data["arbitration_ref"], "report:arbitration")
        report.verify_acceptance(binding, context, data, candidate)
        return candidate, before_hash

    @staticmethod
    def _row(request, binding, report, version, frozen_hash):
        data = request["input"]
        capability = request["capability_id"]
        prefix = _record_ref(binding, data["action_id"])
        artifact = prefix + ("/candidate" if capability == SAVE else "/version")
        return {
            "schema_version": 1,
            "capability_id": capability,
            "request_id": request["request_id"],
            "project_id": binding["project_id"],
            "action_id": data["action_id"],
            "input_digest": data["input_digest"],
            "version": version,
            "frozen_hash": frozen_hash,
            "artifact_ref": artifact,
            "native_receipt_ref": prefix + "/receipt",
            "path_ref": artifact
            if capability == SAVE
            else require_ref(report.stable_ref, "report:stable"),
            "committed": capability == SAVE,
            "decision": {
                field: data[field]
                for field in ("decision_ref", "delegation_version", "pause_version")
            },
        }

    @staticmethod
    def _persist(request: Json, row: Json, stable: Path, directory: Path) -> Json:
        path = _record_path(directory, row["action_id"])
        try:
            directory.mkdir(parents=True, exist_ok=True)
            atomic_json(path, row)
        except OSError:
            if not path.exists():
                return receipt(
                    request,
                    status="failed",
                    error=Rejection("NATIVE_FAILED", "report:version-write").error,
                )
            return _write_unknown(request, writes=None)
        if row["capability_id"] == SAVE:
            return _report_receipt(request, row)
        try:
            # The version and its baseline are persisted before replacing the
            # stable path. A lost acknowledgment leaves the same action pending.
            if row["before_hash"] != row["frozen_hash"]:
                atomic_write(stable, row["body"].encode("utf-8"))
            atomic_json(path, {**row, "committed": True})
        except OSError:
            return _write_unknown(request, writes=None)
        return _report_receipt(request, row, current=row["version"])

    def _replay(self, request, action, row, stable, directory, records, binding, context, deadline):
        if row["capability_id"] != request["capability_id"] or not (
            row["input_digest"] == action.input_digest == action.actual_digest
        ):
            raise Rejection("ACTION_CONFLICT", "report:action-binding")
        if row["capability_id"] == SAVE:
            return _report_receipt(request, row, replay=True)
        if row["committed"]:
            try:
                current, _ = _current(stable, records)
            except (OSError, Rejection):
                return _write_unknown(request)
            return _report_receipt(request, row, replay=True, current=current)
        try:
            actual = _file_hash(stable)
        except OSError:
            return _write_unknown(request)
        if actual not in (row["before_hash"], row["frozen_hash"]):
            error = Rejection("STATE_VERSION_MISMATCH", row["artifact_ref"]).error
            error["evidence_refs"].extend(
                f"report:{label}/{digest or 'missing'}"
                for label, digest in (
                    ("before", row["before_hash"]),
                    ("frozen", row["frozen_hash"]),
                    ("observed", actual),
                )
            )
            return receipt(request, status="failed", error=error)
        replace_stable = actual != row["frozen_hash"]
        if replace_stable:
            self.writes.verify_decision(request, context, binding)
            self.access.check_deadline(deadline)
        try:
            if replace_stable:
                atomic_write(stable, row["body"].encode("utf-8"))
            atomic_json(_record_path(directory, action.action_id), {**row, "committed": True})
        except OSError:
            return _write_unknown(request, writes=None if replace_stable else 0)
        return _report_receipt(
            request, row, replay=True, current=row["version"], writes=int(replace_stable)
        )


def _record_path(directory: Path, action_id: str) -> Path:
    return scoped_path(directory / (canonical_sha256(action_id) + ".json"), directory)


def _record_ref(binding: ResolveReceipt, action_id: str) -> str:
    return "mcp:report/" + canonical_sha256(
        [binding["workspace_id"], binding["project_id"], action_id]
    )


def _records(directory: Path, binding: ResolveReceipt) -> list[Json]:
    records = []
    for path in directory.glob("*.json"):
        row = read_json(scoped_path(path, directory))
        if (
            row is None
            or row.get("schema_version") != 1
            or row.get("project_id") != binding["project_id"]
            or path != _record_path(directory, row["action_id"])
            or hashlib.sha256(row["body"].encode("utf-8")).hexdigest() != row["frozen_hash"]
        ):
            raise ValueError("Inconsistent report version evidence")
        prefix = _record_ref(binding, row["action_id"])
        capability = row["capability_id"]
        if (
            capability not in (SAVE, UPDATE)
            or row["native_receipt_ref"] != prefix + "/receipt"
            or row["artifact_ref"] != prefix + ("/candidate" if capability == SAVE else "/version")
        ):
            raise ValueError("Inconsistent report reference binding")
        records.append(row)
    return records


def _file_hash(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def _replacement_confirmed(row: Json, actual: str | None) -> bool:
    # Identical before/after content cannot prove whether a lost replace occurred.
    return actual == row["frozen_hash"] and actual != row["before_hash"]


def _current(stable: Path, records: list[Json]) -> tuple[int, str | None]:
    actual = _file_hash(stable)
    updates = [row for row in records if row["capability_id"] == UPDATE]
    latest = max(updates, key=lambda row: row["version"], default=None)
    if latest is not None and not latest["committed"] and _replacement_confirmed(latest, actual):
        return latest["version"], actual
    committed = max(
        (row for row in updates if row["committed"]), key=lambda r: r["version"], default=None
    )
    if actual != (committed["frozen_hash"] if committed else None):
        # H5 must establish the version baseline for any pre-existing main report.
        raise Rejection("EVIDENCE_UNAVAILABLE", "report:stable-baseline", status="failed")
    return committed["version"] if committed else 0, actual


def _write_unknown(request: Json, *, writes: int | None = 0) -> Json:
    return receipt(
        request,
        status="unknown",
        project_writes=writes,
        error=Rejection("RECONCILIATION_REQUIRED", "report:version-and-stable-path").error,
    )


def _report_receipt(
    request: Json, row: Json, *, current: int | None = None, replay=False, writes: int | None = None
) -> Json:
    result = {
        field: row[field]
        for field in (
            "project_id",
            "action_id",
            "input_digest",
            "version",
            "path_ref",
            "artifact_ref",
        )
    }
    if current is not None:
        result["current_version"] = current
        if replay:
            result["original_receipt_ref"] = row["native_receipt_ref"]
    return receipt(
        request,
        status="replayed" if replay else "succeeded",
        result=result,
        native_ref=row["native_receipt_ref"],
        project_writes=(0 if replay else 1) if writes is None else writes,
    )
