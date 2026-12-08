"""A bounded analysis branch; uses the existing output lock/cache, never schedules MD."""

import hashlib
import io
import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

from ..workflow.approval import content_hash
from .cache import analyzer_identity, write_outputs
from .io import sha256_file
from .local_structure import analyze_local_structure_frame
from .local_structure_io import LocalFrame, load_selected_local_frames
from .local_structure_models import FrameSelection, LocalStructureAnalysisParameters
from .local_structure_statistics import summarize_local_structure
from .models import AnalysisRecord, AnalysisRequest, GateStatus, QualityGateResult, TerminalStatus


def _atomic_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(content)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _frame_hash(frame: LocalFrame | None) -> str | None:
    if frame is None:
        return None
    digest = hashlib.sha256()
    for name, value in [
        ("cell", np.asarray(frame.data.cell)),
        ("pbc", frame.data.cell.pbc),
        *[
            (name, np.asarray(frame.data.particles[name]))
            for name in sorted(frame.data.particles.keys())
        ],
    ]:
        array = np.ascontiguousarray(value)
        digest.update(str((name, array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    digest.update(str((frame.index, frame.step, frame.time_ps)).encode())
    digest.update("|".join(frame.elements.tolist()).encode())
    return digest.hexdigest()


def _load_result(path: Path, meta_path: Path) -> dict[str, Any] | None:
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if sha256_file(path) != meta["sha256"]:
            return None
        with np.load(path, allow_pickle=False) as data:
            return {
                **meta["frame"],
                "ids": data["ids"],
                "elements": data["elements"],
                "metrics": {key: data[f"metric:{key}"] for key in meta["metrics"]},
                "validity": {key: data[f"valid:{key}"] for key in meta["metrics"]},
            }
    except (OSError, ValueError, KeyError):
        return None


def _save_result(path: Path, meta_path: Path, result: dict[str, Any]) -> None:
    buffer = io.BytesIO()
    arrays = {"ids": result["ids"], "elements": result["elements"]}
    arrays.update({f"metric:{key}": value for key, value in result["metrics"].items()})
    arrays.update({f"valid:{key}": value for key, value in result["validity"].items()})
    np.savez_compressed(buffer, **arrays)
    _atomic_bytes(path, buffer.getvalue())
    frame = {
        key: value
        for key, value in result.items()
        if key not in ("ids", "elements", "metrics", "validity")
    }
    _atomic_bytes(
        meta_path,
        json.dumps(
            {"sha256": sha256_file(path), "frame": frame, "metrics": list(result["metrics"])},
            ensure_ascii=False,
        ).encode(),
    )


def run_local_structure_analysis(
    request: AnalysisRequest, resolved: dict[str, Path], identity: dict[str, str], output_dir: Path
) -> AnalysisRecord:
    start = datetime.now(UTC)
    p = LocalStructureAnalysisParameters.model_validate(request.parameters)
    if request.unit_system.length != "angstrom":
        raise ValueError("local-structure geometry and cutoffs currently require angstrom")
    reference = None
    if p.reference_ref is not None:
        if p.reference_frame is None:
            raise ValueError("explicit reference frame is required")
        choice = FrameSelection(
            indices=(p.reference_frame,), plan_ref=p.frames.plan_ref, reason="明确参考构型"
        )
        reference = next(
            load_selected_local_frames(resolved[p.reference_ref], choice, p.type_map, p.timestep_ps)
        )
    mapping = (
        json.loads(resolved[p.mapping_ref].read_text(encoding="utf-8")) if p.mapping_ref else {}
    )
    method = p.model_dump(
        mode="json", exclude={"frames", "current_ref", "reference_ref", "mapping_ref"}
    )
    implementation = content_hash(analyzer_identity())
    results, receipts = [], []
    for frame in load_selected_local_frames(
        resolved[p.current_ref], p.frames, p.type_map, p.timestep_ps
    ):
        key = content_hash(
            {
                "method": method,
                "current": _frame_hash(frame),
                "reference": _frame_hash(reference),
                "mapping": mapping,
                "implementation": implementation,
            }
        )
        path = output_dir / "frames" / f"{key}.npz"
        meta_path = path.with_suffix(".json")
        result = _load_result(path, meta_path)
        if result is None:
            result = analyze_local_structure_frame(frame, reference, p, mapping)
            _save_result(path, meta_path, result)
        results.append(result)
        receipts.append(
            {
                "frame": frame.index,
                "step": frame.step,
                "time_ps": frame.time_ps,
                "path": path.relative_to(output_dir).as_posix(),
                "sha256": sha256_file(path),
                "metadata_path": meta_path.relative_to(output_dir).as_posix(),
                "metadata_sha256": sha256_file(meta_path),
                "identity": key,
            }
        )
    summary = summarize_local_structure(results, p.quantiles)
    has_values = any(row["count_valid"] for row in summary["spatial"])
    status = GateStatus.WARNING if summary["issues"] else GateStatus.PASSED
    if not has_values:
        status = GateStatus.INCONCLUSIVE
    gate = QualityGateResult(
        gate_id="local-data",
        gate_name="数据可分析范围",
        status=status,
        metrics={"selected_frames": len(results), "valid_metrics": len(summary["spatial"])},
        thresholds={},
        evidence_refs=request.artifact_refs,
        failure_codes=("NO_VALID_LOCAL_METRICS",) if not has_values else (),
    )
    record = AnalysisRecord.create(
        analysis_id=request.analysis_id,
        analyzer_version="local-structure-v1",
        input_hashes=request.artifact_hashes,
        parameters={
            "property_kind": "local_stress_distortion",
            "local_structure_parameters": p.model_dump(mode="json"),
        },
        statistics={
            "analysis_cache_identity": identity,
            "local_structure": summary,
            "frames": receipts,
        },
        quality_gates=(gate,),
        claims=(),
        terminal_status=TerminalStatus.PROVISIONAL_RESULT
        if has_values
        else TerminalStatus.INCONCLUSIVE,
        artifact_refs=request.artifact_refs,
        started_at=start,
        completed_at=datetime.now(UTC),
    )
    write_outputs(output_dir, record)
    return record
