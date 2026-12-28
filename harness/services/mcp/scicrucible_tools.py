"""P0-05 SciCrucible calls through the existing fixed-entrypoint CLI adapter."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_materials.knowledge.contracts import ArtifactRef, SciCrucibleRequest, canonical_sha256
from llm_materials.knowledge.scicrucible import SciCrucibleClient, normalize_result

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
    read_json,
    receipt,
    require_digest,
    require_fields,
    require_ref,
    require_version,
    scoped_path,
)

PREFIX = "materials.scicrucible."
PUBLISH = PREFIX + "publish"
READ = Capability("scicrucible", "scicrucible:read")
CAPABILITIES = {
    PREFIX + "capabilities": READ,
    PREFIX + "query": READ,
    PREFIX + "export": Capability("scicrucible", "scicrucible:export", write=True),
    # Additional offline IDs registered in the P0-05 change log.
    PREFIX + "probe": READ,
    PREFIX + "expand": READ,
    PREFIX + "prepare_calculation": Capability("scicrucible", "scicrucible:export", write=True),
    PREFIX + "stage_calculation": Capability("scicrucible", "scicrucible:export", write=True),
    # P0-05 C3 candidate. The native action name is publish_calculation.
    PUBLISH: Capability("scicrucible", "scicrucible:publish", write=True),
}
DEFERRED = {"prepare_calculation", "stage_calculation", "publish"}


@dataclass(frozen=True)
class ExportEvidence:
    artifacts: tuple[ArtifactRef, ...]
    provenance_ref: str
    complete: bool


@dataclass(frozen=True)
class SourceScope:
    source_ref: str
    datasets: frozenset[Path]
    expand_sources: frozenset[str] = frozenset()
    artifact_root: Path | None = None
    output_root: Path | None = None
    artifact_root_ref: str = "."
    # The host verifies allowed fields, selectors and any transitive source
    # references in requirements, source manifests and task packages.
    check_export_inputs: Callable[[SciCrucibleRequest], None] | None = None
    # The native client does not return export ArtifactRefs or a provenance
    # reference uniformly. With raw=None the host must independently bind the
    # complete set of expected artifacts to this export and verify provenance.
    read_export: Callable[[SciCrucibleRequest, Json | None], ExportEvidence | None] | None = None
    # H2 supplies the per-caller policy for projections and exact filters in
    # the bound source. Capabilities do not read a dataset.
    check_read_inputs: Callable[[SciCrucibleRequest, CallContext], None] | None = None
    # Verify a trusted terminal decision bound to the original action and
    # output, including that the original export can no longer write there.
    verify_export_failure: Callable[[SciCrucibleRequest, Action, str, CallContext], None] | None = (
        None
    )


def _result(call_status: str, summary: Json | None = None, refs: list[str] | None = None) -> Json:
    return {"native_call_status": call_status, "summary": summary, "record_refs": refs or []}


def _unknown(
    request: Json, *, writes: int | None = 0, result: Json | None = None, **refs: Any
) -> Json:
    error = Rejection("RECONCILIATION_REQUIRED", "scicrucible:original-result").error
    return receipt(
        request,
        status="unknown",
        error=error,
        result=result or _result("unknown"),
        project_writes=writes,
        **refs,
    )


class SciCrucibleTools:
    def __init__(
        self,
        access: ProjectAccess,
        client: SciCrucibleClient,
        sources: dict[tuple[str, str], SourceScope],
        *,
        writes: WriteAuthority | None = None,
    ) -> None:
        self.access = access
        self.client = client
        self.sources = sources
        self.writes = writes
        # Local, private evidence for offline reads. Deployment must bind a
        # durable authorized lookup source before advertising these references.
        self._evidence: dict[tuple[str, str, str], Json] = {}
        self._requests: dict[tuple[str, str, str, str], str] = {}

    def call(self, request: Json, context: CallContext) -> Json:
        return self._call(request, context)

    def finalize_export_failure(
        self, request: Json, context: CallContext, *, resolution_ref: str
    ) -> Json:
        """Resolve a pending export using a host-verified terminal decision."""
        if resolution_ref is None:
            return receipt(
                request,
                status="rejected",
                result=_result("not_called"),
                error=Rejection("INVALID_PARAMETER", "scicrucible:terminal-decision").error,
            )
        return self._call(request, context, resolution_ref=resolution_ref)

    def _call(
        self, request: Json, context: CallContext, *, resolution_ref: str | None = None
    ) -> Json:
        try:
            binding, deadline = self.access.authorize(request, context, CAPABILITIES)
            action = request["capability_id"].removeprefix(PREFIX)
            if resolution_ref is not None:
                require_ref(resolution_ref, "scicrucible:terminal-decision")
                if action != "export":
                    raise Rejection("INVALID_PARAMETER", "scicrucible:terminal-decision")
            if action in DEFERRED:
                raise Rejection("CAPABILITY_UNAVAILABLE", "scicrucible:candidate")
            scope = self.sources.get((binding["workspace_id"], binding["project_id"]))
            if scope is None:
                raise Rejection("CAPABILITY_UNAVAILABLE", "scicrucible:binding")
            require_ref(scope.source_ref, "scicrucible:source-ref")
            native = self._parse(request["input"], action, scope, binding)
            if action == "export":
                return self._export(
                    request, context, binding, deadline, scope, native, resolution_ref
                )
            if action != "capabilities":
                if scope.check_read_inputs is None:
                    raise Rejection("CAPABILITY_UNAVAILABLE", "scicrucible:read-scope-policy")
                scope.check_read_inputs(native, context)
            self.access.check_deadline(deadline)
            return self._execute(request, context, scope, native, deadline)[0]
        except Rejection as exc:
            # The deferred publish entry follows C3. A rejected C3 call has
            # no native result, while B may return a not-called diagnostic.
            result = None if request.get("capability_id") == PUBLISH else _result("not_called")
            return receipt(request, status=exc.status, result=result, error=exc.error)
        except (OSError, ValueError):
            error = Rejection("EVIDENCE_UNAVAILABLE", "scicrucible:binding-evidence").error
            return receipt(request, status="failed", result=_result("not_called"), error=error)

    @staticmethod
    def _parse(
        data: Json,
        action: str,
        scope: SourceScope,
        binding: ResolveReceipt,
    ) -> SciCrucibleRequest:
        raw = data.get("native_request")
        if not isinstance(raw, dict) or not isinstance(raw.get("payload"), dict):
            raise Rejection("INVALID_PARAMETER", "input:native_request")
        if raw.get("project_id") not in (None, binding["project_id"]):
            raise Rejection("ACCESS_DENIED", "identity:native-project")
        if raw.get("action") != action or raw.get("schema_version") != (
            "llm-mc-scicrucible-request/1.0"
        ):
            raise Rejection("INVALID_PARAMETER", "input:native-action")
        if action != "export":
            require_fields(data, {"native_request"})
            if raw.get("artifact_root") is not None:
                raise Rejection("INVALID_PARAMETER", "input:artifact_root")
        requested = raw["payload"]
        for field in ("limit", "max_chars", "max_records"):
            if field in requested:
                require_version(requested[field], f"native:{field}")
        if "summary_only" in requested and type(requested["summary_only"]) is not bool:
            raise Rejection("INVALID_PARAMETER", "native:summary_only")
        try:
            canonical_sha256(raw)
            native = SciCrucibleRequest.model_validate(raw)
        except (TypeError, ValueError):
            raise Rejection("INVALID_PARAMETER", "input:native_request") from None
        payload = native.payload
        if hasattr(payload, "dataset") and (
            payload.dataset not in scope.datasets or payload.dataset.resolve() != payload.dataset
        ):
            raise Rejection("ACCESS_DENIED", "scicrucible:dataset-scope")
        if action == "expand" and payload.source_id not in scope.expand_sources:
            raise Rejection("ACCESS_DENIED", "scicrucible:source-scope")
        # These values are passed as separate CLI tokens. In particular,
        # expand's multi-value --columns must not inject another option.
        for field in ("query", "source_id", "view", "record_ids", "property_ids", "columns"):
            values = getattr(payload, field, None)
            if isinstance(values, str):
                values = [values]
            if values and any(value.startswith("-") or "\x00" in value for value in values):
                raise Rejection("INVALID_PARAMETER", f"native:{field}")
        return native

    def _execute(
        self,
        request: Json,
        context: CallContext,
        scope: SourceScope,
        native: SciCrucibleRequest,
        deadline: datetime,
    ) -> tuple[Json, Json | None]:
        export = native.action == "export"
        binding = self.client.binding
        timeout = min(self.client.timeout, (deadline - self.access.clock()).total_seconds())
        if timeout <= 0:
            raise Rejection("DEADLINE_EXCEEDED", "request:deadline_at")
        if binding.status == "available":
            if (
                binding.root is None
                or not binding.root.is_absolute()
                or not binding.python.is_absolute()
                or binding.python.resolve() != binding.python
            ):
                raise Rejection("CAPABILITY_UNAVAILABLE", "scicrucible:fixed-entrypoint")
            scripts = binding.root / "scripts"
            script = "material_dataset.py"
            if native.action in {"probe", "expand"}:
                script = "evidence_query.py"
            elif export and native.payload.route != "dataset":
                script = "research_materials.py"
            scoped_path(scripts / script, binding.root)
        client = SciCrucibleClient(binding, runner=self.client.runner, timeout=timeout)
        try:
            raw = client.execute(native, workspace=native.artifact_root or Path(".")).model_dump(
                mode="json"
            )
        except (OSError, ValueError):
            return _unknown(request, writes=None if export else 0), None
        diagnostic = (raw.get("error") or {}).get("code")
        if diagnostic in {"timeout", "invalid_json", "invalid_json_object"}:
            return _unknown(request, writes=None if export else 0), None
        call_status = (
            "not_called"
            if diagnostic
            in {
                "missing_entrypoint",
                "launch_failed",
                "capability_unavailable",
                "invalid_artifact_or_output",
            }
            else "called"
        )
        try:
            return self._summarize(request, context, scope, native, raw, call_status), raw
        except (TypeError, ValueError, Rejection):
            return _unknown(request, writes=None if export else 0), raw

    def _summarize(
        self,
        request: Json,
        context: CallContext,
        scope: SourceScope,
        native: SciCrucibleRequest,
        raw: Json,
        call_status: str,
    ) -> Json:
        diagnostic = (raw.get("error") or {}).get("code")
        summary = normalize_result(raw, request=native)
        # Native diagnostics may contain locations or arbitrarily long text.
        # The private raw receipt retains it along with the original status.
        summary["issues"] = [
            {"code": issue["code"]}
            | (
                {"native_code": issue["native_code"]}
                if issue.get("native_code")
                in (
                    "native_failure",
                    "invalid_artifact_or_output",
                )
                else {}
            )
            | (
                {"reason": issue["reason"]}
                if issue.get("reason")
                in (
                    "limit",
                    "record_limit",
                    "max_chars",
                    "character_limit",
                    "char_budget",
                )
                else {}
            )
            for issue in summary["issues"]
        ]
        payload = raw["payload"]
        summary.update(source_ref=require_ref(scope.source_ref, "scicrucible:source-ref"))
        if diagnostic != "capability_unavailable":
            summary["source_type"] = "scicrucible"
        if isinstance(payload.get("catalog_sha256"), str):
            summary["catalog_sha256"] = require_digest(
                payload["catalog_sha256"], "scicrucible:catalog-sha256"
            )
        # The original normalizer accepts missing returned_records as zero.
        # P0-05 requires explicit confirmation of both zero counts for query.
        if (
            native.action == "query"
            and summary["operation_status"] == "no_match"
            and (
                type(summary["matched_records"]) is not int
                or summary["matched_records"] != 0
                or type(summary["returned_records"]) is not int
                or summary["returned_records"] != 0
                or payload.get("truncated") is True
            )
        ):
            summary.update(
                operation_status="failed",
                data_status=None,
                issues=[{"code": "ZERO_MATCH_EVIDENCE_MISSING"}],
            )
        for field in ("matched_records", "returned_records"):
            count = summary[field]
            if count is not None and (type(count) is not int or count < 0):
                raise ValueError("Invalid SciCrucible count")
        if (
            native.action == "query"
            and not native.payload.summary_only
            and summary["operation_status"] == "ok"
        ):
            matched, returned = summary["matched_records"], summary["returned_records"]
            records = payload.get("records")
            if (
                not isinstance(records, list)
                or any(not isinstance(record, dict) for record in records)
                or returned != len(records)
                or matched is None
                or matched < returned
                or (summary["data_status"] != "truncated" and matched != returned)
            ):
                summary.update(
                    operation_status="failed",
                    data_status=None,
                    issues=[{"code": "QUERY_RECORD_EVIDENCE_MISSING"}],
                )
        key = (context.workspace_id, context.project_id)
        ref = None
        if call_status == "called":
            evidence = {**raw, "native_request": native.model_dump(mode="json")}
            ref = "mcp:scicrucible/native/" + canonical_sha256([*key, evidence])
            self._evidence[(*key, ref)] = deepcopy(evidence)
            self._requests[(*key, request["capability_id"], request["request_id"])] = ref
        summary["receipt_ref"] = ref
        summary_ref = "mcp:scicrucible/summary/" + canonical_sha256(summary)
        self._evidence[(*key, summary_ref)] = deepcopy(summary)
        refs = [
            f"{ref}#/payload/{field}/{index}"
            for field in ("records", "candidates")
            if isinstance(payload.get(field), list)
            for index, record in enumerate(payload[field])
            if ref is not None and isinstance(record, dict) and summary["operation_status"] == "ok"
        ]
        if (
            native.action == "expand" and ref and summary["operation_status"] == "ok"
            and native.payload.line is not None and payload.get("content")
        ):
            # Only the opaque reference leaves the source-scoped private receipt.
            refs.append(f"{ref}#/payload/content")
        result = _result(call_status, summary, refs)
        code = summary["operation_status"]
        options = {"native_ref": ref, "summary_ref": summary_ref, "result": result}
        if code in {"ok", "no_match"}:
            return receipt(request, **options)
        if native.action == "export" and call_status == "called":
            return _unknown(request, writes=None, **options)
        error_code = "CAPABILITY_UNAVAILABLE" if code == "unavailable" else "NATIVE_FAILED"
        if diagnostic == "invalid_artifact_or_output" or any(
            issue["code"] == "INVALID_PARAMETER" for issue in summary["issues"]
        ):
            error_code = "INVALID_PARAMETER"
        return receipt(
            request,
            status="failed" if call_status == "called" else "rejected",
            error=Rejection(error_code, "scicrucible:original-result").error,
            **options,
        )

    def _export(
        self,
        request: Json,
        context: CallContext,
        binding: ResolveReceipt,
        deadline: datetime,
        scope: SourceScope,
        native: SciCrucibleRequest,
        resolution_ref: str | None,
    ) -> Json:
        if self.writes is None or scope.artifact_root is None or scope.output_root is None:
            raise Rejection("CAPABILITY_UNAVAILABLE", "scicrucible:export-binding")
        root = Path(binding["authoritative_project_root"])
        artifact_root = scoped_path(scope.artifact_root, root)
        output_root = scoped_path(scope.output_root, artifact_root)
        if native.artifact_root != artifact_root:
            raise Rejection("ACCESS_DENIED", "scicrucible:artifact-root")
        output = scoped_path(native.payload.output_dir, output_root)
        if output == output_root:
            raise Rejection("ACCESS_DENIED", "scicrucible:output-dir")
        action = Action.read(request["input"])
        require_fields(request["input"], ACTION_FIELDS | {"native_request"})
        directory = scoped_path(root / ".mcp-export-actions", root)
        if output.is_relative_to(directory) or directory.is_relative_to(output):
            raise Rejection("ACCESS_DENIED", "scicrucible:output-dir")
        path = scoped_path(directory / (canonical_sha256(action.action_id) + ".json"), root)
        with self.writes.hold(binding, context):
            self.access.check_deadline(deadline)
            prior = read_json(path)
            if prior is not None:
                if resolution_ref is not None:
                    return self._finalize_failure(
                        request, context, action, prior, scope, native, output, path, resolution_ref
                    )
                return self._replay(request, action, prior, scope, native, output, path)
            if resolution_ref is not None:
                raise Rejection("RESOURCE_NOT_FOUND", "scicrucible:original-export")
            action.verify_digest()
            self.writes.verify_decision(request, context, binding)
            if scope.read_export is None:
                raise Rejection("CAPABILITY_UNAVAILABLE", "scicrucible:export-evidence-reader")
            if scope.check_export_inputs is None:
                raise Rejection("CAPABILITY_UNAVAILABLE", "scicrucible:export-scope-policy")
            if native.payload.route == "task_view":
                scoped_path(native.payload.package_dir, artifact_root)
            for value in vars(native.payload).values():
                if isinstance(value, ArtifactRef):
                    self._verify_artifact(value, artifact_root)
            scope.check_export_inputs(native)
            if output.exists():
                raise Rejection("ACTION_CONFLICT", "scicrucible:existing-output")
            self._check_output_reservation(directory, output)
            self.access.check_deadline(deadline)
            directory.mkdir(exist_ok=True)
            record = {
                "action_id": action.action_id,
                "input_digest": action.input_digest,
                "request_id": request["request_id"],
                "source_ref": scope.source_ref,
                "native_request": native.model_dump(mode="json"),
            }
            atomic_json(path, record)
            try:
                answer, raw = self._execute(request, context, scope, native, deadline)
            except Rejection as exc:
                answer, raw = (
                    receipt(
                        request,
                        status=exc.status,
                        error=exc.error,
                        result=_result("not_called"),
                    ),
                    None,
                )
            try:
                if answer["status"] == "succeeded":
                    answer["result"]["export"] = self._read_export(
                        scope,
                        native,
                        raw,
                        output,
                        answer["result"]["summary"],
                    )
                    answer["project_write_count"] = 1
            except (OSError, ValueError, Rejection):
                answer = _unknown(
                    request,
                    writes=None,
                    result=answer["result"],
                    native_ref=answer["native_receipt_ref"],
                    summary_ref=answer["derived_summary_ref"],
                )
            try:
                atomic_json(path, {**record, "receipt": answer, "raw": raw})
            except (OSError, ValueError):
                return _unknown(request, writes=None)
            return answer

    @staticmethod
    def _verify_artifact(ref: ArtifactRef, root: Path, *, exported_to: Path | None = None) -> None:
        target = scoped_path(root / ref.relative_path, exported_to or root)
        try:
            ref.resolve(root)
        except ValueError:
            raise Rejection("DIGEST_MISMATCH", "scicrucible:artifact") from None
        except OSError:
            raise Rejection("EVIDENCE_UNAVAILABLE", "scicrucible:artifact") from None
        if not target.is_file():
            raise Rejection("EVIDENCE_UNAVAILABLE", "scicrucible:artifact")

    def _read_export(
        self,
        scope: SourceScope,
        native: SciCrucibleRequest,
        raw: Json | None,
        output: Path,
        summary: Json | None,
    ) -> Json:
        evidence = scope.read_export(native, raw) if scope.read_export else None
        if evidence is None or not evidence.artifacts:
            raise Rejection("EVIDENCE_UNAVAILABLE", "scicrucible:export-receipt")
        for ref in evidence.artifacts:
            self._verify_artifact(ref, native.artifact_root, exported_to=output)
        return {
            "artifact_root": require_ref(scope.artifact_root_ref, "scicrucible:export-root"),
            "artifact_refs": [ref.model_dump(mode="json") for ref in evidence.artifacts],
            "provenance_ref": require_ref(evidence.provenance_ref, "scicrucible:export-provenance"),
            "complete": (
                evidence.complete
                and native.payload.route != "task_view"
                and (summary or {}).get("data_status") != "truncated"
            ),
        }

    def _replay(
        self,
        request: Json,
        action: Action,
        prior: Json,
        scope: SourceScope,
        native: SciCrucibleRequest,
        output: Path,
        path: Path,
    ) -> Json:
        if not self._verify_export_replay(action, prior, scope):
            return _unknown(request)
        answer = prior.get("receipt")
        if answer is None or answer["status"] == "unknown":
            try:
                answer = self._reconcile_export(request, prior, scope, native, output, path)
            except OSError:
                return _unknown(request)
            if answer is None:
                return _unknown(request)
        elif answer["status"] == "succeeded":
            try:
                self._verify_export_receipt(answer, native, output)
            except (Rejection, ValueError):
                return _unknown(request)
        return {
            **answer,
            "request_id": receipt(request)["request_id"],
            "project_write_count": 0,
            "status": "replayed" if answer["status"] == "succeeded" else answer["status"],
        }

    @staticmethod
    def _check_output_reservation(directory: Path, output: Path) -> None:
        for path in directory.glob("*.json"):
            prior = read_json(scoped_path(path, directory))
            if prior is None or (prior.get("receipt") or {}).get("status") not in (None, "unknown"):
                continue
            reserved = Path(prior["native_request"]["payload"]["output_dir"])
            if output.is_relative_to(reserved) or reserved.is_relative_to(output):
                raise Rejection("ACTION_CONFLICT", "scicrucible:pending-output")

    def _verify_export_replay(self, action: Action, prior: Json, scope: SourceScope) -> bool:
        if prior["action_id"] != action.action_id or not (
            prior["input_digest"] == action.input_digest == action.actual_digest
        ):
            raise Rejection("ACTION_CONFLICT", "scicrucible:action-binding")
        source_ref = self._export_source(prior)
        if source_ref is None:
            return False
        if source_ref != scope.source_ref:
            raise Rejection("ACTION_CONFLICT", "scicrucible:source-binding")
        return True

    def _finalize_failure(
        self, request, context, action, prior, scope, native, output, path, resolution_ref
    ) -> Json:
        if scope.verify_export_failure is None:
            raise Rejection("CAPABILITY_UNAVAILABLE", "scicrucible:terminal-decision-policy")
        if not self._verify_export_replay(action, prior, scope):
            return _unknown(request)
        if prior.get("resolution_ref") == resolution_ref:
            return self._replay(request, action, prior, scope, native, output, path)
        answer = prior.get("receipt") or _unknown(request)
        if answer["status"] != "unknown":
            raise Rejection("ACTION_CONFLICT", "scicrucible:terminal-export")
        scope.verify_export_failure(native, action, resolution_ref, context)
        # Corroborated artifacts take precedence over a failure disposition.
        try:
            if confirmed := self._reconcile_export(request, prior, scope, native, output, path):
                return self._replay(
                    request, action, {**prior, "receipt": confirmed}, scope, native, output, path
                )
        except OSError:
            return _unknown(request)
        error = Rejection("NATIVE_FAILED", resolution_ref).error
        failed = {
            **answer,
            "request_id": receipt(request)["request_id"],
            "status": "failed",
            "project_write_count": 0,
            "error": error,
        }
        try:
            atomic_json(
                path,
                {
                    **prior,
                    "receipt": failed,
                    "resolution_ref": resolution_ref,
                    "pending_receipt": prior.get("receipt"),
                },
            )
        except (OSError, ValueError):
            return _unknown(request)
        return failed

    @staticmethod
    def _export_source(prior: Json) -> str | None:
        # Older completed actions record the source only in their summary.
        result = (prior.get("receipt") or {}).get("result") or {}
        return prior.get("source_ref") or (result.get("summary") or {}).get("source_ref")

    def _reconcile_export(
        self,
        request: Json,
        prior: Json,
        scope: SourceScope,
        native: SciCrucibleRequest,
        output: Path,
        path: Path,
    ) -> Json | None:
        answer = prior.get("receipt") or _unknown(request)
        raw = prior.get("raw")
        summary = (answer.get("result") or {}).get("summary")
        if raw is not None and (summary is None or summary["operation_status"] != "ok"):
            return None
        try:
            export = self._read_export(scope, native, raw, output, summary)
            confirmed = {
                **answer,
                "status": "succeeded",
                "project_write_count": 1,
                "error": None,
                "result": {**answer["result"], "export": export},
            }
            host_ref = export["provenance_ref"] if raw is None else None
        except (OSError, ValueError, Rejection):
            return None
        atomic_json(path, {**prior, "receipt": confirmed, "host_evidence_ref": host_ref})
        return confirmed

    def _verify_export_receipt(
        self, answer: Json, native: SciCrucibleRequest, output: Path
    ) -> None:
        for ref in answer["result"]["export"]["artifact_refs"]:
            self._verify_artifact(
                ArtifactRef.model_validate(ref),
                native.artifact_root,
                exported_to=output,
            )

    def lookup(
        self,
        binding: ResolveReceipt,
        subject: str,
        kind: str,
        key: str,
        attempt: str | None,
    ) -> str | None:
        """A4 evidence reader. The project adapter checks authorization before invoking it."""
        pair = (binding["workspace_id"], binding["project_id"])
        if attempt is not None:
            return None
        if subject != PREFIX + "export":
            if kind == "request_id":
                return self._requests.get((*pair, subject, key))
            if kind == "receipt_ref":
                evidence = self._evidence.get((*pair, key))
                if evidence is not None and subject == PREFIX + str(evidence.get("action")):
                    return key
            return None
        root = Path(binding["authoritative_project_root"])
        scope = self.sources.get(pair)
        if scope is None or scope.artifact_root is None or scope.output_root is None:
            return None
        directory = scoped_path(root / ".mcp-export-actions", root)
        for path in directory.glob("*.json"):
            prior = read_json(scoped_path(path, directory))
            if (
                prior is None
                or self._export_source(prior) != scope.source_ref
                or (answer := prior.get("receipt")) is None
            ):
                continue
            if answer["status"] not in {"succeeded", "failed"}:
                continue
            ref = (
                answer["native_receipt_ref"]
                or prior.get("host_evidence_ref")
                or prior.get("resolution_ref")
            )
            matched = ref == key if kind == "receipt_ref" else prior.get(kind) == key
            if ref and matched:
                if answer["status"] == "succeeded":
                    native = SciCrucibleRequest.model_validate(prior["native_request"])
                    artifact_root = scoped_path(scope.artifact_root, root)
                    if native.artifact_root != artifact_root:
                        return None
                    try:
                        output_root = scoped_path(scope.output_root, artifact_root)
                        output = scoped_path(native.payload.output_dir, output_root)
                        self._verify_export_receipt(answer, native, output)
                    except (Rejection, ValueError):
                        return None
                return ref
        return None
