"""Freeze verified execution/analysis outputs for the native research importer."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path, PureWindowsPath
from typing import Any, Literal

from pydantic import Field, model_validator

from ..analysis.models import AnalysisRecord
from ..contracts.common import NonEmptyStr, StrictContract
from ..execution.collection import ExecutionArtifactManifest, LocalSyncReceipt
from ..execution.dispatcher import execution_input_hash
from ..execution.models import ExecutionAttempt, ExecutionTask
from .contracts import ArtifactRef, canonical_sha256


class PropertyExport(StrictContract):
    property_id: NonEmptyStr
    output_path: NonEmptyStr
    value_path: list[str | int] = Field(min_length=1)
    quantity: dict[str, Any]
    interpretation: NonEmptyStr


class ResultExportRequest(StrictContract):
    project_id: NonEmptyStr
    source_type: Literal["execution", "analysis"]
    task_ref: str | None = None
    attempt_ref: str | None = None
    manifest_ref: str | None = None
    sync_ref: str | None = None
    analysis_ref: str | None = None
    actual_input_ref: NonEmptyStr
    backend: dict[str, Any]
    convergence_state: Literal["converged", "not_converged", "not_assessed"]
    quality_state: Literal["usable", "limited", "rejected", "not_assessed"]
    origin_type: Literal["calculation", "derived", "prediction"] = "calculation"
    properties: list[PropertyExport] = Field(min_length=1)
    missing_outputs: list[NonEmptyStr] = Field(default_factory=list)
    limitations: list[NonEmptyStr] = Field(default_factory=list)
    max_artifact_bytes: int = Field(default=1048576, ge=1)
    external_input_paths: list[NonEmptyStr] = Field(default_factory=list)

    @model_validator(mode="after")
    def required_receipts(self) -> ResultExportRequest:
        refs = (self.task_ref, self.attempt_ref, self.manifest_ref, self.sync_ref)
        if self.source_type == "execution" and not all(refs):
            raise ValueError("execution requires task, attempt, manifest and sync receipts")
        if self.source_type == "analysis" and not self.analysis_ref:
            raise ValueError("analysis requires analysis receipt")
        if self.source_type == "analysis" and self.origin_type == "calculation":
            raise ValueError("analysis-only export must retain derived or prediction origin")
        if len({p.property_id for p in self.properties}) != len(self.properties):
            raise ValueError("duplicate property mapping")
        if self.actual_input_ref in self.external_input_paths:
            raise ValueError("actual input metadata must remain frozen")
        if len(set(self.external_input_paths)) != len(self.external_input_paths):
            raise ValueError("duplicate external input path")
        canonical_sha256(self.model_dump(mode="json"))
        return self


class ResultPackageReceipt(StrictContract):
    package_dir: Path
    package_id: NonEmptyStr
    content_sha256: NonEmptyStr


def _bytes_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _check_shared(value: Any) -> None:
    if isinstance(value, dict):
        forbidden = {
            "server_root",
            "local_root",
            "hostname",
            "host",
            "api_key",
            "apikey",
            "password",
            "token",
            "secret",
            "credentials",
            "authorization",
        }
        for key, item in value.items():
            if str(key).lower() in forbidden:
                raise ValueError("private metadata cannot be exported")
            _check_shared(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_shared(item)
    elif isinstance(value, str) and (
        value.startswith(("/", "\\\\")) or PureWindowsPath(value).drive
    ):
        raise ValueError("private absolute path cannot be exported")


def _read(root: Path, name: str) -> bytes:
    # Reuse the portable path contract before touching the filesystem.
    ArtifactRef(
        relative_path=name, sha256="0" * 64, size_bytes=0, media_type="application/octet-stream"
    )
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("source path escapes root")
    return path.read_bytes()


def export_result_package(
    *, source_root: Path, descriptor: ResultExportRequest, output_dir: Path
) -> ResultPackageReceipt:
    """Validate existing receipts, bind actual bytes, and atomically freeze a small package."""
    root = source_root.resolve()
    output_dir = output_dir.resolve()
    if output_dir.is_relative_to(root) or root.is_relative_to(output_dir):
        raise ValueError("result package output overlaps source root")
    files: dict[str, bytes] = {}
    external_inputs: dict[str, dict[str, Any]] = {}
    external_scope = "producer_verified_external_not_locally_reverified"

    def load(name: str | None) -> Any:
        if name is None:
            raise ValueError("missing receipt")
        return json.loads(_read(root, name))

    def freeze(name: str, data: bytes) -> dict[str, Any]:
        if len(data) > descriptor.max_artifact_bytes:
            raise ValueError("artifact exceeds small-package limit")
        if name in files and files[name] != data:
            raise ValueError("artifact collision")
        try:
            parsed = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            parsed = None
        if parsed is not None:
            _check_shared(parsed)
        files[name] = data
        return ArtifactRef(
            relative_path=name,
            sha256=hashlib.sha256(data).hexdigest(),
            size_bytes=len(data),
            media_type="application/json",
        ).model_dump()

    def freeze_input(name: str, data: bytes) -> None:
        if name != descriptor.actual_input_ref and (
            len(data) > descriptor.max_artifact_bytes or name in descriptor.external_input_paths
        ):
            external_inputs[name] = {
                "sha256": hashlib.sha256(data).hexdigest(),
                "size_bytes": len(data),
                "verification_scope": external_scope,
            }
        else:
            freeze("inputs/" + name, data)

    refs: list[dict[str, Any]] = []
    analysis_ref = None
    known: dict[str, dict[str, Any]] = {}
    if descriptor.source_type == "execution":
        task = ExecutionTask.model_validate(load(descriptor.task_ref))
        attempt = ExecutionAttempt.model_validate(load(descriptor.attempt_ref))
        manifest_raw = load(descriptor.manifest_ref)
        manifest = ExecutionArtifactManifest.model_validate(manifest_raw)
        sync = LocalSyncReceipt.model_validate(load(descriptor.sync_ref))
        original = {k: v for k, v in manifest_raw.items() if k != "manifest_id"}
        original["created_at"] = manifest.created_at.isoformat()
        expected_id = hashlib.sha256(
            json.dumps(original, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if expected_id != manifest.manifest_id or sync.manifest_id != manifest.manifest_id:
            raise ValueError("collection manifest fingerprint mismatch")
        if (
            attempt.task_id != task.task_id
            or attempt.attempt_id != manifest.attempt_id
            or not manifest.archive_completed
        ):
            raise ValueError("execution receipt identity mismatch")
        if Path(sync.local_root).resolve() != root:
            raise ValueError("sync local root mismatch")
        input_files = task.forward_files
        if set(descriptor.external_input_paths) - set(input_files):
            raise ValueError("external input is not bound to execution receipt")
        for name in input_files:
            data = _read(root, name)
            freeze_input(name, data)
        input_hash = execution_input_hash(root, input_files)
        if input_hash != task.input_hash:
            raise ValueError("actual input hash differs from execution receipt")
        known = {
            a.relative_path: a.model_dump()
            for a in manifest.artifacts
            if a.relative_path in sync.synced_files
        }
        state = attempt.normalized_state.value
        execution_state = {
            "FINISHED": "completed",
            "FAILED": "failed",
            "TERMINATED": "cancelled",
        }.get(state, "unknown")
        refs = [
            {
                "task_id": task.task_id,
                "run_id": task.run_id,
                "attempt_id": attempt.attempt_id,
                "scheduler_job_id": attempt.scheduler_job_id,
            }
        ]
        receipt_ref = "receipts/execution.json"
        receipt = {
            **refs[0],
            "input_hash": input_hash,
            "manifest_id": manifest.manifest_id,
            "artifacts": [a.model_dump() for a in manifest.artifacts],
            "synced_files": sync.synced_files,
            "archive_completed": True,
            "execution_state": execution_state,
        }
        if external_inputs:
            receipt["external_inputs"] = external_inputs
        scheme = "llm-mc-execution-input/1.0"
        if descriptor.analysis_ref:
            analysis = AnalysisRecord.model_validate(load(descriptor.analysis_ref))
            for name, expected in analysis.input_hashes.items():
                data = _read(root, name)
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError("analysis input fingerprint mismatch")
                if name not in known and name not in input_files:
                    raise ValueError("analysis input is not bound to execution")
                if name in known and known[name]["sha256"] != expected:
                    raise ValueError("analysis input differs from execution output")
            analysis_ref = "receipts/analysis.json"
            freeze(analysis_ref, _bytes_json(analysis.model_dump(mode="json")))
    else:
        record = AnalysisRecord.model_validate(load(descriptor.analysis_ref))
        input_files = list(record.input_hashes)
        if set(descriptor.external_input_paths) - set(input_files):
            raise ValueError("external input is not bound to analysis receipt")
        for name, expected in record.input_hashes.items():
            data = _read(root, name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("analysis input fingerprint mismatch")
            freeze_input(name, data)
        input_hash = canonical_sha256(dict(record.input_hashes))
        for name in record.artifact_refs:
            data = _read(root, name)
            known[name] = {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
        execution_state = (
            "failed" if record.terminal_status.value == "FAILED_WITH_DIAGNOSIS" else "completed"
        )
        receipt = record.model_dump(mode="json")
        receipt_ref = analysis_ref = "receipts/analysis.json"
        scheme = "llm-mc-analysis-inputs/1.0"
    freeze(receipt_ref, _bytes_json(receipt))
    if descriptor.actual_input_ref not in input_files:
        raise ValueError("actual input must be bound by receipt inputs")
    actual = load(descriptor.actual_input_ref)
    required = {"composition", "structure_ref", "method", "parameters"}
    if (
        not isinstance(actual, dict)
        or not required <= actual.keys()
        or actual.keys() - required - {"structure_absence_reason"}
    ):
        raise ValueError("invalid actual input fields")
    if actual["structure_ref"] is None and not actual.get("structure_absence_reason"):
        raise ValueError("absent structure requires explicit reason")
    if actual["structure_ref"] is not None:
        structure = ArtifactRef.model_validate(actual["structure_ref"])
        if structure.relative_path not in input_files:
            raise ValueError("structure must be a frozen input")
        if structure.relative_path in external_inputs:
            raise ValueError("structure must remain a frozen input")
        data = structure.resolve(root).read_bytes()
        actual["structure_ref"] = freeze("inputs/" + structure.relative_path, data)
    actual["input_hash"] = input_hash
    properties = []
    artifacts = []
    for prop in descriptor.properties:
        data = _read(root, prop.output_path)
        archive = known.get(prop.output_path)
        if (
            archive is None
            or archive["sha256"] != hashlib.sha256(data).hexdigest()
            or archive["size_bytes"] != len(data)
        ):
            raise ValueError("output fingerprint missing or differs from receipt")
        value = json.loads(data)
        for key in prop.value_path:
            value = value[key]
        if canonical_sha256(value) != canonical_sha256(prop.quantity):
            raise ValueError("mapped quantity differs from actual output")
        if descriptor.source_type == "analysis" and not any(
            claim.value == prop.quantity.get("value")
            and claim.unit == prop.quantity.get("unit")
            and claim.uncertainty == prop.quantity.get("uncertainty")
            for claim in record.claims
        ):
            raise ValueError("quantity is not bound to an analysis claim")
        artifact = freeze("outputs/" + prop.output_path, data)
        if artifact not in artifacts:
            artifacts.append(artifact)
        properties.append(
            {
                "property_id": prop.property_id,
                "quantity": prop.quantity,
                "output_ref": artifact,
                "value_path": prop.value_path,
                "interpretation": prop.interpretation,
            }
        )
    result = {
        "project_id": descriptor.project_id,
        "execution_refs": refs,
        "analysis_ref": analysis_ref,
        "receipt_ref": receipt_ref,
        "backend": descriptor.backend,
        "actual_input": actual,
        "execution_state": execution_state,
        "convergence_state": descriptor.convergence_state,
        "quality_state": descriptor.quality_state,
        "properties": properties,
        "artifacts": artifacts,
        "missing_outputs": descriptor.missing_outputs,
        "limitations": [
            *descriptor.limitations,
            *(f"External input {name}: {external_scope}" for name in external_inputs),
        ],
        "origin_type": descriptor.origin_type,
    }
    result["result_id"] = "result-" + canonical_sha256(result)
    freeze("result.json", _bytes_json(result))
    metadata = {
        name: {
            k: v
            for k, v in ArtifactRef(
                relative_path=name,
                sha256=hashlib.sha256(data).hexdigest(),
                size_bytes=len(data),
                media_type="application/json",
            )
            .model_dump()
            .items()
            if k != "relative_path"
        }
        for name, data in files.items()
    }
    manifest_data: dict[str, Any] = {
        "schema_version": "llm-mc-result-package/1.0",
        "files": metadata,
        "input_digest": {
            "scheme": scheme,
            "files": input_files,
            "sha256": input_hash,
            "actual_input_ref": descriptor.actual_input_ref,
        },
    }
    if external_inputs:
        manifest_data["input_digest"]["external_inputs"] = external_inputs
    content = canonical_sha256(manifest_data)
    manifest_data.update(content_sha256=content, package_id="result-package-" + content[:24])
    files["manifest.json"] = _bytes_json(manifest_data)
    if output_dir.exists():
        actual_files = {
            p.relative_to(output_dir).as_posix(): p.read_bytes()
            for p in output_dir.rglob("*")
            if p.is_file()
        }
        if actual_files != files:
            raise ValueError("existing result package conflict")
    else:
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".result-", dir=output_dir.parent) as temporary:
            staged = Path(temporary) / "package"
            staged.mkdir()
            for name, data in files.items():
                path = staged / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            staged.rename(output_dir)
    return ResultPackageReceipt(
        package_dir=output_dir, package_id=manifest_data["package_id"], content_sha256=content
    )
