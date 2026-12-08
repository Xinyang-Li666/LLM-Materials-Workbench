"""Immutable actual observations and explicit experiment source packages."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from llm_materials.design.contracts import CandidateBatch, ObservationBatch, ObservationRecord
from llm_materials.design.data import artifact_ref, read_ref
from llm_materials.knowledge.contracts import ArtifactRef, canonical_sha256


def _write(path, value):
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf8"
    )
    if path.exists() and path.read_bytes() != data:
        raise ValueError("immutable observation conflict")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(data)


def receive_observations(batch: ObservationBatch, *, project_root: Path) -> ArtifactRef:
    root = project_root.resolve()
    task = read_ref(batch.task_ref, root)
    if type(task.get("test_only")) is not bool or task["test_only"] != batch.test_only:
        raise ValueError("observation synthetic identity differs from task")
    candidate_ids = None
    if batch.candidate_batch_ref:
        candidates = CandidateBatch.model_validate(read_ref(batch.candidate_batch_ref, root))
        if candidates.task_ref != batch.task_ref:
            raise ValueError("candidate batch belongs to another observation task")
        candidate_task = read_ref(candidates.task_ref, root)
        if (
            type(candidate_task.get("test_only")) is not bool
            or candidate_task["test_only"] != batch.test_only
        ):
            raise ValueError("observation synthetic identity differs from candidate task")
        candidate_rows = read_ref(candidates.candidates_ref, root)
        if not isinstance(candidate_rows, list) or any(
            not isinstance(row, dict)
            or not isinstance(row.get("candidate_id"), str)
            or not row["candidate_id"].strip()
            for row in candidate_rows
        ):
            raise ValueError("candidate batch requires explicit candidate identities")
        candidate_ids = {row["candidate_id"] for row in candidate_rows}
        if len(candidate_ids) != len(candidate_rows):
            raise ValueError("candidate batch contains duplicate identities")
    for ref in batch.source_files:
        ref.resolve(root)
    rows = [ObservationRecord.model_validate(row) for row in read_ref(batch.records_ref, root)]
    if not rows or len({r.row_id for r in rows}) != len(rows):
        raise ValueError("nonempty unique observations required")
    for row in rows:
        if (
            candidate_ids is not None
            and row.candidate_id is not None
            and row.candidate_id not in candidate_ids
        ):
            raise ValueError("observation refers to unknown candidate")
        if row.measurement_status == "success" and (
            row.value_semantics == "missing"
            or (row.value_semantics == "point" and row.value is None)
        ):
            raise ValueError("successful measurement requires point or interval observation")
        if row.origin != batch.origin or row.method_identity != batch.method_identity:
            raise ValueError("observation origin/method mismatch")
        if row.source_ref not in batch.source_files:
            raise ValueError("undeclared raw source")
        row.source_ref.resolve(root)
        if row.measurement_status in ("failed", "pending") and (
            row.value is not None
            or row.value_semantics != "missing"
            or not row.quality.get("failure_reason")
        ):
            raise ValueError("failed/pending measurement requires missing value and reason")
        if row.measurement_status == "success" and (
            row.temperature_K is None or not row.unit or not row.site_fractions
        ):
            raise ValueError("actual condition/composition missing")
    digest = canonical_sha256(batch.model_dump(mode="json"))
    path = (root / "design/observations" / (digest + ".json")).resolve()
    if not path.is_relative_to(root):
        raise ValueError("observation path escapes project")
    _write(path, batch.model_dump(mode="json"))
    return artifact_ref(path, root)


def export_observation_package(
    batch_ref: ArtifactRef, *, project_root: Path, output_dir: Path
) -> dict:
    root = project_root.resolve()
    batch = ObservationBatch.model_validate(read_ref(batch_ref, root))
    receive_observations(batch, project_root=root)
    if batch.origin != "experiment":
        raise ValueError("experiment package requires experimental observations")
    out = output_dir.resolve()
    if out == root or not out.is_relative_to(root):
        raise ValueError("package must remain in project root")
    records = read_ref(batch.records_ref, root)
    data = dict(
        schema_version="llm-mc-experiment/1.0",
        task_ref=batch.task_ref.model_dump(mode="json"),
        candidate_batch_ref=batch.candidate_batch_ref.model_dump(mode="json")
        if batch.candidate_batch_ref
        else None,
        records=records,
        method_identity=batch.method_identity,
        test_only=batch.test_only,
    )
    _write(out / "experiment.json", data)
    files = {
        "experiment.json": {
            "sha256": hashlib.sha256((out / "experiment.json").read_bytes()).hexdigest(),
            "size_bytes": (out / "experiment.json").stat().st_size,
        }
    }
    for source_index, ref in enumerate(batch.source_files):
        source = ref.resolve(root)
        name = "sources/" + str(source_index) + ".json"
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise ValueError("source conflict")
        if not target.exists():
            target.write_bytes(source.read_bytes())
        files[name] = {"sha256": ref.sha256, "size_bytes": ref.size_bytes}
    manifest = dict(
        schema_version="llm-mc-experiment-package/1.0",
        observation_ref=batch_ref.model_dump(mode="json"),
        files=files,
        record_ids=[r["row_id"] for r in records],
        property_scope=["thermal_conductivity"],
        test_only=batch.test_only,
    )
    manifest["package_sha256"] = canonical_sha256(manifest)
    _write(out / "manifest.json", manifest)
    return manifest
