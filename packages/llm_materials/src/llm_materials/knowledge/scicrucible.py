"""Fixed-argv local adapter; never imports the external application's internals."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING as _TYPE_CHECKING
from typing import Any

from pydantic import Field

from ..config.models import KnowledgeConfig
from ..contracts.common import StrictContract
from .contracts import (
    ArtifactRef,
    EmptyPayload,
    ResultStatus,
    SciCrucibleRequest,
    SciCrucibleResult,
)

if _TYPE_CHECKING:
    from .result_export import ResultExportRequest as ResultExportRequest
    from .result_export import export_result_package as export_result_package


_EXPORT_NAMES = {"ResultExportRequest", "export_result_package"}


def __getattr__(name: str) -> Any:
    # Keep these re-exports available without loading analysis on read-only use.
    if name in _EXPORT_NAMES:
        from . import result_export

        return getattr(result_export, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(globals().keys() | _EXPORT_NAMES)


class SciCrucibleBinding(StrictContract):
    root: Path | None
    python: Path
    source: str
    status: str


class CapabilitySnapshot(StrictContract):
    status: str
    source_identity: dict[str, Any] = Field(default_factory=dict)
    capabilities: dict[str, str] = Field(default_factory=dict)
    skill_readable: bool = False
    cli_supported: bool = False
    interface_verified: bool = False


def resolve_scicrucible_binding(config: KnowledgeConfig) -> SciCrucibleBinding:
    explicit = config.scicrucible_project_root
    root = (explicit if explicit is not None else config.scicrucible_source.parent).resolve()
    python = (config.scicrucible_python or Path(sys.executable)).resolve()
    valid = (
        any(
            (root / "scripts" / name).is_file()
            for name in ("material_dataset.py", "evidence_query.py")
        )
        and python.is_file()
    )
    return SciCrucibleBinding(
        root=root if valid else None,
        python=python,
        source="explicit" if explicit is not None else "wiki_parent",
        status="available" if valid else "unavailable",
    )


def _environment() -> dict[str, str]:
    # Deliberate allowlist: do not forward API tokens or provider credentials.
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in {
            "PATH",
            "SYSTEMROOT",
            "WINDIR",
            "TEMP",
            "TMP",
            "COMSPEC",
            "PATHEXT",
            "SCICRUCIBLE_APPROVAL_ROOT",
        }
    }
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def preflight_output(output_dir: Path, workspace: Path) -> dict[str, Any]:
    """Describe the exact root check without creating or relocating output."""
    base = workspace.resolve()
    target = output_dir.resolve()
    within = target.is_relative_to(base)
    return {
        "allowed_root": str(base),
        "target": str(target),
        "within_allowed_root": within,
        "relative_path": target.relative_to(base).as_posix() if within else None,
        "suggested_relative_path": None if within else f"exports/{target.name or 'result'}",
    }


def _contains_pointer(value: Any, path: str) -> bool:
    for token in path[1:].split("/"):
        key = token.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict) and key in value:
            value = value[key]
        else:
            return False
    return True


def _projected_missing(
    action: str, payload: dict[str, Any], request: SciCrucibleRequest | None
) -> list[dict[str, Any]]:
    # query returns nested dicts under records[].data, even when the source
    # path indexes an array. expand uses its own dotted, flat projection.
    if request is None or action not in ("query", "expand") or request.action != action:
        return []
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        return []
    records = [record for record in records if isinstance(record, dict)]
    missing = []
    for column in request.payload.columns:
        if action == "query":
            count = sum(not _contains_pointer(record.get("data", {}), column) for record in records)
        else:
            count = sum(column not in record for record in records)
        if count:
            field = {"pointer": column} if action == "query" else {"field": column}
            missing.append({"code": "FIELD_MISSING", **field, "missing_record_count": count})
    return missing


def normalize_result(
    receipt: dict[str, Any],
    *,
    request: SciCrucibleRequest | None = None,
    workspace: Path | None = None,
) -> dict[str, Any]:
    """Interpret a receipt without changing its raw bytes or provenance."""
    envelope = "ok" in receipt
    transport_ok = not envelope or receipt["ok"] is True
    result = receipt.get("result") if envelope else receipt
    result = result if isinstance(result, dict) else {}
    payload = result.get("payload") or {}
    action = result.get("action", request.action if request else None)
    status = result.get("status")
    error = result.get("error") or receipt.get("error") or {}
    error_code = error.get("code")
    if not transport_ok or status not in ("ok", "no_match", "unavailable", "failed", "conflict"):
        status = "failed"
    if status == "ok":
        native = payload.get("status")
        if native in ("conflict", "unavailable", "no_match"):
            status = native
        elif native in ("error", "failed") or payload.get("ok") is False:
            status = "failed"

    issues: list[dict[str, Any]] = []
    data_status = None
    truncated = payload.get("truncated") is True
    matched = payload.get("matched_records")
    returned = payload.get("returned_records")
    if (
        status == "ok"
        and not truncated
        and (
            (
                action in ("query", "expand")
                and type(matched) is int
                and matched == 0
                and not returned
            )
            or (action == "probe" and payload.get("candidates") == [])
        )
    ):
        status = "no_match"

    scope = {
        "query": "query_window",
        "expand": "source_window",
        "probe": "discovery_window",
        "export": "export",
    }.get(action, "action_receipt")
    if request is not None and action == "query" and request.payload.summary_only:
        scope = "catalog_summary"
    if action == "export" and request is not None and request.payload.route == "task_view":
        scope = "task_view"

    if status == "no_match":
        data_status = "empty"
        issues.append({"code": "NO_MATCH"})
    elif status == "ok":
        data_status = "complete"
        missing = _projected_missing(action, payload, request)
        if missing:
            data_status = "missing_fields"
        issues.extend(missing)
        if truncated:
            data_status = "truncated"
            issues.append({"code": "RESULT_TRUNCATED", "reason": payload.get("truncation_reason")})
    elif status == "unavailable":
        missing_binding = error_code == "capability_unavailable" and (
            not (result.get("source_identity") or {}).get("root")
            or (result.get("source_identity") or {}).get("root") == "None"
        )
        issues.append({"code": "BINDING_MISSING" if missing_binding else "ACTION_UNAVAILABLE"})
    else:
        details = payload.get("details")
        details = details if isinstance(details, str) else ""
        native_error = payload.get("error") or {}
        native_code = native_error.get("code") if isinstance(native_error, dict) else None
        if details.startswith("Unknown properties:"):
            issues.append({"code": "INVALID_PARAMETER", "pointer": "/payload/property_ids"})
        elif details == "Only valid JSON pointers supported":
            issues.append(
                {"code": "INVALID_PARAMETER", "fields": ["/payload/columns", "/payload/where"]}
            )
        elif details.startswith("Unknown field: "):
            data_status = "missing_fields"
            issues.append(
                {"code": "FIELD_MISSING", "pointer": details.removeprefix("Unknown field: ")}
            )
        elif details.startswith("Unknown record IDs:") or native_code == "record_unknown":
            issues.append({"code": "INVALID_PARAMETER", "pointer": "/payload/record_ids"})
        elif native_code == "source_changed" or error_code == "wiki_window_mismatch":
            issues.append({"code": "SOURCE_CHANGED", "pointer": "/payload/expected_sha256"})
        elif native_code == "source_unknown":
            issues.append({"code": "INVALID_PARAMETER", "pointer": "/payload/source_id"})
        elif native_code in ("invalid_selector", "selector_required"):
            issues.append({"code": "INVALID_PARAMETER", "pointer": "/payload"})
        elif error_code == "invalid_artifact_or_output":
            issues.append(
                {
                    "code": "INVALID_PARAMETER",
                    "fields": ["/artifact_root", "/payload"],
                    "native_code": error_code,
                }
            )
        elif error_code == "INVALID_PARAMETER":
            issues.append({"code": "INVALID_PARAMETER"})
        else:
            issues.append({"code": "EXECUTION_FAILED", "native_code": error_code or native_code})

    # An evidence finding must be explicitly recorded; record counts or
    # transport state alone cannot establish scientific sufficiency.
    if payload.get("evidence_status") == "insufficient":
        issues.append({"code": "INSUFFICIENT_EVIDENCE"})

    summary = {
        "schema_version": "scicrucible-result-summary/1.0",
        "action": action,
        "transport_status": "ok" if transport_ok else "failed",
        "operation_status": status,
        "data_status": data_status,
        "data_scope": scope,
        "matched_records": matched,
        "returned_records": returned,
        "issues": issues,
        "receipt_ref": result.get("receipt_ref"),
    }
    if workspace is not None and request is not None and hasattr(request.payload, "output_dir"):
        try:
            output = preflight_output(request.payload.output_dir, workspace)
        except (ValueError, OSError, RuntimeError):
            pass  # Preserve the original error when path resolution itself fails.
        else:
            summary["output_preflight"] = output
            if not output["within_allowed_root"] and issues:
                issues[0]["pointer"] = "/payload/output_dir"
            elif error_code == "invalid_artifact_or_output" and issues:
                issues[0]["diagnostic"] = "check_input_artifact_refs"
    return summary


class SciCrucibleParameterError(ValueError):
    code = "INVALID_PARAMETER"


def public_request_contracts() -> dict[str, Any]:
    from .contracts import (
        DatasetExport,
        ExpandPayload,
        ProbePayload,
        QueryPayload,
        TaskCompileExport,
        TaskViewExport,
    )

    return {
        "query": QueryPayload.model_json_schema(),
        "expand": ExpandPayload.model_json_schema(),
        "probe": ProbePayload.model_json_schema(),
        "export": {
            "dataset": DatasetExport.model_json_schema(),
            "task_compile": TaskCompileExport.model_json_schema(),
            "task_view": TaskViewExport.model_json_schema(),
        },
        "property_dictionary": {
            "status": "unknown",
            "lookup": "Use query summary_only for the current dataset and actual selectors.",
        },
        "query_pointer_fields": ["columns", "where"],
        "expand_field_syntax": "dotted_path",
        "export_output_scope": "runtime_project_artifact_root",
    }


class SciCrucibleClient:
    def __init__(
        self,
        binding: SciCrucibleBinding,
        *,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
        timeout: float = 30,
    ) -> None:
        self.binding = binding
        self.runner = runner
        self.timeout = timeout

    def execute(self, request: SciCrucibleRequest, *, workspace: Path) -> SciCrucibleResult:
        identity = {
            "root": str(self.binding.root),
            "python": str(self.binding.python),
            "binding_source": self.binding.source,
        }

        def result(
            status: ResultStatus,
            payload: dict[str, Any] | None = None,
            error: dict[str, Any] | None = None,
            artifact_refs: list[ArtifactRef] | None = None,
        ) -> SciCrucibleResult:
            return SciCrucibleResult(
                status=status,
                action=request.action,
                capability_id="scicrucible." + request.action,
                source_identity=identity,
                payload=payload or {},
                error=error,
                artifact_refs=artifact_refs or [],
            )

        if self.binding.status != "available" or (
            request.action.endswith("_calculation") and isinstance(request.payload, EmptyPayload)
        ):
            return result("unavailable", error={"code": "capability_unavailable"})
        root = self.binding.root
        if root is None:
            return result("unavailable", error={"code": "capability_unavailable"})
        p = request.payload
        script = "material_dataset.py"
        args = []
        if request.action in ("probe", "expand"):
            script = "evidence_query.py"
            args = ["--root", str(root), request.action]
            if request.action == "probe":
                args += ["--query", p.query, "--limit", str(p.limit)]
            else:
                args += [
                    "--source-id",
                    p.source_id,
                    "--limit",
                    str(p.limit),
                    "--where",
                    json.dumps(p.where, ensure_ascii=False),
                ]
                if p.line is not None:
                    args += ["--line", str(p.line), "--expected-sha256", p.expected_sha256]
                for rid in p.record_ids:
                    args += ["--record-id", rid]
                if p.columns:
                    args += ["--columns", *p.columns]
        elif request.action == "query":
            args = [
                "query",
                "--dataset",
                str(p.dataset),
                "--limit",
                str(p.limit),
                "--max-chars",
                str(p.max_chars),
                "--where",
                json.dumps(p.where, ensure_ascii=False),
            ]
            for flag, values in (("--record-id", p.record_ids), ("--property", p.property_ids)):
                for value in values:
                    args += [flag, value]
            if p.columns:
                args += ["--columns", *p.columns]
            if p.summary_only:
                args += ["--summary-only"]
        elif request.action.endswith("_experiment"):
            try:
                if request.action in {"prepare_experiment", "stage_experiment"}:
                    output = preflight_output(p.output_dir, workspace)
                    out = Path(output["target"])
                    if not output["within_allowed_root"]:
                        raise ValueError("output_dir escapes workspace")
                if request.action == "prepare_experiment":
                    package = p.observation_package.resolve()
                    if request.artifact_root is None or not package.is_relative_to(
                        request.artifact_root.resolve()
                    ):
                        raise ValueError("observation package escapes artifact root")
                    args = [
                        "prepare-experiment",
                        "--observation-package",
                        str(package),
                        "--profile",
                        str(p.profile_ref.resolve(request.artifact_root)),
                        "--dataset",
                        str(p.dataset),
                        "--expected-catalog-sha256",
                        p.expected_catalog_sha256,
                        "--output-dir",
                        str(out),
                    ]
                elif request.action == "stage_experiment":
                    args = [
                        "stage-experiment",
                        "--prepared",
                        str(p.prepared_dir),
                        "--confirmation",
                        str(p.confirmation_ref.resolve(request.artifact_root)),
                        "--output-dir",
                        str(out),
                    ]
                else:
                    batch = p.batch_ref.resolve(request.artifact_root)
                    if (
                        batch.name != "batch.json"
                        or json.loads(batch.read_text(encoding="utf8")).get("source_kind")
                        != "project_experiment"
                    ):
                        raise ValueError("publication requires frozen experiment batch")
                    args = [
                        "commit",
                        "--batch",
                        str(batch.parent),
                        "--dataset",
                        str(p.dataset),
                        "--expected-catalog-sha256",
                        p.expected_catalog_sha256,
                    ]
            except (ValueError, OSError, KeyError, TypeError):
                return result("failed", error={"code": "invalid_artifact_or_output"})
        elif request.action.endswith("_calculation"):
            try:
                if request.action in {"prepare_calculation", "stage_calculation"}:
                    output = preflight_output(p.output_dir, workspace)
                    out = Path(output["target"])
                    if not output["within_allowed_root"]:
                        raise ValueError("output_dir escapes workspace")
                if request.action == "prepare_calculation":
                    feedback = p.feedback_package
                    if p.result_request is not None:
                        from .result_export import ResultExportRequest, export_result_package

                        package = export_result_package(
                            source_root=p.source_root,
                            descriptor=ResultExportRequest.model_validate(p.result_request),
                            output_dir=out / "result-package",
                        )
                        imported = self._invoke(
                            root,
                            "research_materials.py",
                            [
                                "import-llm-mc-result",
                                "--package",
                                str(package.package_dir),
                                "--output-dir",
                                str(out / "feedback"),
                            ],
                        )
                        if imported[0] != "ok":
                            return result(imported[0], imported[1], imported[2])
                        record_path = Path(imported[1]["record_path"])
                        feedback = (out / "feedback" / record_path).parent.resolve()
                        if not feedback.is_relative_to((out / "feedback").resolve()):
                            raise ValueError("native feedback receipt escapes output")
                    args = [
                        "prepare-calculation",
                        "--feedback-package",
                        str(feedback),
                        "--profile",
                        str(p.profile_ref.resolve(request.artifact_root)),
                        "--dataset",
                        str(p.dataset),
                        "--expected-catalog-sha256",
                        p.expected_catalog_sha256,
                        "--output-dir",
                        str(out / "prepared" if p.result_request is not None else out),
                    ]
                elif request.action == "stage_calculation":
                    args = [
                        "stage-calculation",
                        "--prepared",
                        str(p.prepared_dir),
                        "--confirmation",
                        str(p.confirmation_ref.resolve(request.artifact_root)),
                        "--output-dir",
                        str(out),
                    ]
                else:
                    batch = p.batch_ref.resolve(request.artifact_root)
                    batch_data = json.loads(batch.read_text(encoding="utf-8"))
                    if (
                        batch.name != "batch.json"
                        or batch_data.get("source_kind") != "llm_mc_calculation"
                    ):
                        raise ValueError("publication requires a frozen calculation batch")
                    # Native reconciliation validates the frozen confirmation, target binding,
                    # and committed lineage before checking the catalog or writing anything.
                    args = [
                        "commit",
                        "--batch",
                        str(batch.parent),
                        "--dataset",
                        str(p.dataset),
                        "--expected-catalog-sha256",
                        p.expected_catalog_sha256,
                    ]
            except (ValueError, OSError, KeyError, TypeError):
                return result("failed", error={"code": "invalid_artifact_or_output"})
        elif request.action == "export":
            try:
                output = preflight_output(p.output_dir, workspace)
                out = Path(output["target"])
                if not output["within_allowed_root"]:
                    raise ValueError("output_dir escapes workspace")

                def ref(value: ArtifactRef) -> str:
                    artifact_root = request.artifact_root
                    if artifact_root is None:
                        raise ValueError("export requires artifact_root")
                    return str(value.resolve(artifact_root))

                if p.route == "dataset":
                    args = [
                        "export",
                        "--dataset",
                        str(p.dataset),
                        "--requirements",
                        ref(p.requirements_ref),
                        "--output-dir",
                        str(out),
                    ]
                    if p.view:
                        args += ["--view", p.view]
                elif p.route == "task_compile":
                    script = "research_materials.py"
                    args = [
                        "compile",
                        "--task",
                        ref(p.task_ref),
                        "--sources",
                        ref(p.sources_ref),
                        "--derivations",
                        ref(p.derivations_ref),
                        "--output-dir",
                        str(out),
                    ]
                else:
                    script = "research_materials.py"
                    args = [
                        "build-view",
                        "--package",
                        str(p.package_dir),
                        "--spec",
                        ref(p.spec_ref),
                        "--max-records",
                        str(p.max_records),
                        "--max-chars",
                        str(p.max_chars),
                        "--output-dir",
                        str(out),
                    ]
            except (ValueError, OSError):
                return result("failed", error={"code": "invalid_artifact_or_output"})
        else:
            args = ["capabilities"]
        status, payload, error = self._invoke(root, script, args)
        if (
            request.action == "expand"
            and p.line is None
            and status == "ok"
            and payload.get("catalog_refreshed") is True
            and "content" in payload
        ):
            # Legacy Wiki reads have no caller digest. Do not adopt a replacement page.
            return result("failed", {"error": {"code": "source_changed"}}, {"code": "source_changed"})
        if request.action == "expand" and p.line is not None and status == "ok":
            # Older adapters can silently ignore options. Never return an unbound window.
            first, last = payload.get("start_line"), payload.get("end_line")
            if (
                payload.get("source_id") != p.source_id
                or payload.get("fingerprint") != p.expected_sha256
                or type(first) is not int or type(last) is not int
                or not 1 <= first <= p.line <= last
                or not isinstance(payload.get("content"), str)
            ):
                return result("failed", error={"code": "wiki_window_mismatch"})
        if request.action.endswith("_calculation"):
            payload = {
                **payload,
                "intermediate_dirs": {
                    "output_dir": str(p.output_dir) if hasattr(p, "output_dir") else None,
                    "result_package": str(p.output_dir / "result-package")
                    if getattr(p, "result_request", None) is not None
                    else None,
                    "feedback_package": str(p.output_dir / "feedback")
                    if getattr(p, "result_request", None) is not None
                    else None,
                    "prepared_dir": str(p.output_dir / "prepared")
                    if getattr(p, "result_request", None) is not None
                    else str(p.output_dir)
                    if request.action == "prepare_calculation"
                    else None,
                },
            }
        artifacts: list[ArtifactRef] = []
        if (
            status == "ok"
            and request.action.endswith(("_calculation", "_experiment"))
            and hasattr(p, "output_dir")
        ):
            for name in (
                "proposal.json",
                "records.json",
                "summary.md",
                "batch.json",
                "prepared/proposal.json",
                "prepared/records.json",
                "prepared/summary.md",
                "result-package/manifest.json",
            ):
                path = (p.output_dir / name).resolve()
                if path.is_file() and path.is_relative_to(workspace.resolve()):
                    data = path.read_bytes()
                    artifacts.append(
                        ArtifactRef(
                            relative_path=path.relative_to(workspace.resolve()).as_posix(),
                            sha256=hashlib.sha256(data).hexdigest(),
                            size_bytes=len(data),
                            media_type="text/markdown"
                            if path.suffix == ".md"
                            else "application/json",
                        )
                    )
        return result(status, payload, error, artifacts)

    def _invoke(
        self, root: Path, script: str, args: list[str]
    ) -> tuple[ResultStatus, dict[str, Any], dict[str, Any] | None]:
        entry = root / "scripts" / script
        if not entry.is_file():
            return "unavailable", {}, {"code": "missing_entrypoint"}
        try:
            completed = self.runner(
                [str(self.binding.python), "-B", str(entry), *args],
                cwd=root,
                shell=False,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=self.timeout,
                env=_environment(),
            )
            if (
                script == "evidence_query.py" and "--expected-sha256" in args
                and completed.returncode == 2 and "unrecognized arguments" in (completed.stderr or "")
            ):
                return "unavailable", {}, {"code": "wiki_window_unsupported"}
            try:
                payload = json.loads(
                    completed.stdout or (completed.stderr if completed.returncode else "")
                )
            except (ValueError, TypeError):
                return "failed", {}, {"code": "invalid_json", "returncode": completed.returncode}
            if not isinstance(payload, dict):
                return "failed", {}, {"code": "invalid_json_object"}
            native = payload.get("status", "ok")
            statuses: dict[str, ResultStatus] = {
                "ok": "ok",
                "no_match": "no_match",
                "conflict": "conflict",
                "unavailable": "unavailable",
                "published": "ok",
                "prepared": "ok",
                "staged": "ok",
                "committed": "ok",
                "already_committed": "ok",
                "imported": "ok",
                "reused": "ok",
                "experiment_prepared": "ok",
                "experiment_staged": "ok",
                "calculation_prepared": "ok",
                "calculation_staged": "ok",
                "replayed": "ok",
            }
            status: ResultStatus = (
                statuses.get(native, "failed") if isinstance(native, str) else "failed"
            )
            if completed.returncode and status != "conflict":
                status = "failed"
            return (
                status,
                payload,
                {"code": "native_failure", "returncode": completed.returncode}
                if status == "failed"
                else None,
            )
        except subprocess.TimeoutExpired:
            return "failed", {}, {"code": "timeout", "retry_safe": False}
        except OSError:
            return "unavailable", {}, {"code": "launch_failed"}


InspectionFingerprint = tuple[str, str, tuple[tuple[str, int | None, int | None], ...]]
_INSPECTIONS: dict[InspectionFingerprint, CapabilitySnapshot] = {}


def inspect_scicrucible(binding: SciCrucibleBinding) -> CapabilitySnapshot:
    if binding.root is None:
        return CapabilitySnapshot(status="unavailable")
    root = binding.root
    skills = tuple((root / ".agents/skills").glob("*/SKILL.md"))
    paths = [
        root / "scripts" / name
        for name in ("material_dataset.py", "evidence_query.py", "research_materials.py")
    ] + [root / "scripts/literature_claims.py", binding.python, *skills]
    fingerprint = (
        str(root),
        str(binding.python),
        tuple(
            (str(p), p.stat().st_mtime_ns, p.stat().st_size)
            if p.is_file()
            else (str(p), None, None)
            for p in paths
        ),
    )
    if fingerprint in _INSPECTIONS:
        return _INSPECTIONS[fingerprint]
    native = SciCrucibleClient(binding).execute(
        SciCrucibleRequest(action="capabilities"), workspace=root
    )
    valid = (
        native.status == "ok"
        and native.payload.get("schema_version") == "scicrucible-material-capabilities/1.0"
    )
    capabilities = {
        name: "unavailable"
        for name in (
            "capabilities",
            "probe",
            "expand",
            "query",
            "export",
            "prepare_calculation",
            "stage_calculation",
            "publish_calculation",
            "prepare_experiment",
            "stage_experiment",
            "publish_experiment",
        )
    }
    if valid:
        capabilities["capabilities"] = "available"
        supported = {
            "query": "scicrucible-material-query/1.0",
            "export": "scicrucible-material-export/1.0",
            "prepare_experiment": "experiment-publication-proposal/1.0",
            "stage_experiment": "experiment-publication-confirmation/1.0",
            "publish_experiment": "llm-mc-experiment-publication/1.0",
            "prepare_calculation": "calculation-publication-proposal/1.0",
            "stage_calculation": "calculation-publication-confirmation/1.0",
            "publish_calculation": "llm-mc-calculation-publication/1.0",
        }
        for name, version in native.payload.get("contracts", {}).items():
            if name in supported and version == supported[name]:
                capabilities[name] = "available"
    evidence = root / "scripts/evidence_query.py"
    if evidence.is_file():
        try:
            help_result = subprocess.run(
                [str(binding.python), "-B", str(evidence), "--help"],
                cwd=root,
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=10,
                env=_environment(),
            )
            if help_result.returncode == 0:
                for action in ("probe", "expand"):
                    if action in help_result.stdout:
                        capabilities[action] = "available"
                if capabilities["expand"] == "available":
                    options = subprocess.run(
                        [str(binding.python), "-B", str(evidence), "expand", "--help"],
                        cwd=root, shell=False, capture_output=True, text=True,
                        encoding="utf-8", timeout=10, env=_environment(),
                    )
                    if options.returncode == 0 and all(
                        flag in options.stdout for flag in ("--line", "--expected-sha256")
                    ):
                        capabilities["wiki_window"] = "available"
        except (OSError, subprocess.TimeoutExpired):
            pass
    cli_supported = any(v == "available" for v in capabilities.values())
    snapshot = CapabilitySnapshot(
        status="available" if cli_supported else "unavailable",
        source_identity={
            **native.source_identity,
            "readable_skills": sorted(p.parent.name for p in skills),
        },
        capabilities=capabilities,
        skill_readable=bool(skills),
        cli_supported=cli_supported,
        interface_verified=False,
    )
    _INSPECTIONS[fingerprint] = snapshot
    return snapshot
