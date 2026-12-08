"""Thin LLM-MatGen orchestration for the approved GAP20 carbon channel."""

from __future__ import annotations

import hashlib
import json
import shlex
import shutil
import tarfile
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

LABEL_FIELDS = frozenset(
    {
        "energy",
        "free_energy",
        "force",
        "forces",
        "stress",
        "virial",
        "cauchy_stress",
        "cauchy_stress_volume_normalized",
        "max_force_norm",
        "mean_force_norm",
    }
)


@dataclass(frozen=True)
class Gap20Inventory:
    archive_sha256: str
    member_size: int
    total_frames: int
    eligible_frames: int
    non_carbon_frames: int
    over_atom_limit_frames: int
    atom_count_min: int
    atom_count_max: int
    label_fields: frozenset[str]


def inventory_gap20_archive(
    archive_path: Path,
    member_name: str,
    *,
    atom_limit: int = 64,
) -> Gap20Inventory:
    """Inventory one exact EXTXYZ member without extracting persistent files."""
    archive_path = archive_path.resolve()
    archive_sha256 = _sha256(archive_path)
    total = eligible = non_carbon = over_limit = 0
    atom_counts: Counter[int] = Counter()
    label_fields: set[str] = set()
    with tarfile.open(archive_path, "r:gz") as archive:
        member = archive.getmember(member_name)
        if not member.isfile():
            raise ValueError("GAP20 archive member must be a regular file")
        stream = archive.extractfile(member)
        if stream is None:
            raise ValueError("GAP20 archive member is unreadable")
        while True:
            line = stream.readline()
            if not line:
                break
            if not line.strip():
                continue
            atom_count = int(line)
            comment = stream.readline().decode("utf-8").strip()
            fields = _header_fields(comment)
            properties = _property_layout(fields.get("Properties", ""))
            species_offset = next(
                (offset for name, _, _, offset in properties if name in {"species", "symbol"}),
                None,
            )
            if species_offset is None:
                raise ValueError("GAP20 EXTXYZ frame has no species property")
            symbols: set[str] = set()
            for _ in range(atom_count):
                values = stream.readline().decode("utf-8").split()
                if len(values) <= species_offset:
                    raise ValueError("truncated GAP20 EXTXYZ atom record")
                symbols.add(values[species_offset])
            total += 1
            atom_counts[atom_count] += 1
            pure_carbon = symbols == {"C"}
            within_limit = atom_count <= atom_limit
            eligible += int(pure_carbon and within_limit)
            non_carbon += int(not pure_carbon)
            over_limit += int(not within_limit)
            label_fields.update(set(fields) & LABEL_FIELDS)
            label_fields.update({name for name, _, _, _ in properties} & LABEL_FIELDS)
    if not atom_counts:
        raise ValueError("GAP20 archive member contains no frames")
    return Gap20Inventory(
        archive_sha256=archive_sha256,
        member_size=member.size,
        total_frames=total,
        eligible_frames=eligible,
        non_carbon_frames=non_carbon,
        over_atom_limit_frames=over_limit,
        atom_count_min=min(atom_counts),
        atom_count_max=max(atom_counts),
        label_fields=frozenset(label_fields),
    )


def collect_gap20(
    *,
    archive_path: Path,
    member_name: str,
    output_root: Path,
    sample_count: int = 500,
) -> dict[str, Any]:
    """Select geometry-only GAP20 frames through LLM-MatGen SOAP-FPS."""
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output_root}")
    inventory = inventory_gap20_archive(archive_path, member_name)
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    if inventory.eligible_frames < sample_count:
        raise ValueError("GAP20 eligible frame count is smaller than the approved sample count")
    output_root.mkdir(parents=True)
    status_path = output_root / "stage-status.json"
    _write_json(status_path, {"status": "running", "channel": "gap20_carbon"})
    try:
        with tempfile.TemporaryDirectory(prefix="r2scan-gap20-") as temporary:
            source = Path(temporary) / "co_0.extxyz"
            _extract_member(archive_path, member_name, source)
            sampled = _run_sampling(
                source, output_root, sample_count, inventory.eligible_frames
            )
        _audit_selected(sampled.selected_path, sample_count)
        result = {
            "selected_count": int(sampled.selected_count),
            "eligible_count": inventory.eligible_frames,
            "total_count": inventory.total_frames,
            "excluded_count": inventory.total_frames - inventory.eligible_frames,
            "labels_removed": sorted(inventory.label_fields),
            "archive_sha256": inventory.archive_sha256,
            "selected_sha256": _sha256(sampled.selected_path),
            "selection_sha256": _sha256(sampled.selection_path),
            "selected_ref": sampled.selected_path.relative_to(output_root).as_posix(),
            "selection_ref": sampled.selection_path.relative_to(output_root).as_posix(),
            "sampler_manifest_ref": sampled.manifest_path.relative_to(output_root).as_posix(),
            "sampling": {
                "method": "soap-fps",
                "allocation": "global",
                "min_distance": 0.0,
                "soap": {
                    "r_cut": 5.0,
                    "n_max": 6,
                    "l_max": 4,
                    "sigma": 0.5,
                    "compression": "mu1nu1",
                    "pooling": "category-mean-std",
                    "periodic": True,
                    "dtype": "float32",
                },
            },
        }
        _write_json(output_root / "inventory.json", _inventory_payload(inventory))
        _write_json(output_root / "summary.json", result)
        _write_json(status_path, {"status": "completed", "channel": "gap20_carbon", **result})
        return result
    except Exception as exc:
        _write_json(
            status_path,
            {"status": "failed", "channel": "gap20_carbon", "error_type": type(exc).__name__},
        )
        raise


def _run_sampling(
    source: Path, output_root: Path, count: int, eligible_count: int
) -> Any:
    readers = import_module("llm_matgen.trajectories.filtering.readers")
    models = import_module("llm_matgen.trajectories.filtering.models")
    representative = import_module("llm_matgen.trajectories.representative")
    soap = import_module("llm_matgen.trajectories.representative.soap")

    def eligible_frames():
        for frame in readers.FilterTrajectoryReader(source, "extxyz").iter_frames():
            if frame.natoms <= 64 and set(int(value) for value in frame.atomic_numbers) == {6}:
                yield models.FilterFrame(
                    atomic_numbers=frame.atomic_numbers,
                    positions=frame.positions,
                    cell=frame.cell,
                    pbc=frame.pbc,
                    forces=None,
                    source_index=frame.source_index,
                    timestep=frame.timestep,
                    metadata={},
                )

    source_spec = representative.SourceSpec(
        name="gap20-co", path=source, input_format="extxyz", cleaned=True
    )
    request = representative.RepresentativeSamplingRequest(
        sources=(source_spec,),
        method="soap-fps",
        count=count,
        allocation="global",
        min_distance=0.0,
        output_root=output_root / "soap-fps",
    )
    descriptor = soap.SOAPDescriptorBackend([6], representative.SOAPConfig())
    engine = representative.RepresentativeSamplingEngine(request, descriptor)
    return engine.run_streaming(
        {"gap20-co": eligible_frames}, {"gap20-co": eligible_count}
    )


def _audit_selected(path: Path, expected_count: int) -> None:
    readers = import_module("llm_matgen.trajectories.filtering.readers")
    count = 0
    for frame in readers.FilterTrajectoryReader(path, "extxyz").iter_frames():
        count += 1
        if frame.natoms > 64 or set(int(value) for value in frame.atomic_numbers) != {6}:
            raise ValueError("selected GAP20 frame violates element or atom-count constraints")
        if frame.forces is not None or set(frame.metadata) & LABEL_FIELDS:
            raise ValueError("selected GAP20 frame retains reference labels")
    if count != expected_count:
        raise ValueError(f"selected GAP20 frame count is {count}, expected {expected_count}")


def _extract_member(archive_path: Path, member_name: str, destination: Path) -> None:
    with tarfile.open(archive_path, "r:gz") as archive:
        member = archive.getmember(member_name)
        if not member.isfile():
            raise ValueError("GAP20 archive member must be a regular file")
        source = archive.extractfile(member)
        if source is None:
            raise ValueError("GAP20 archive member is unreadable")
        with destination.open("wb") as target:
            shutil.copyfileobj(source, target)


def _header_fields(comment: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for token in shlex.split(comment):
        if "=" in token:
            key, value = token.split("=", 1)
            fields[key] = value
    return fields


def _property_layout(value: str) -> list[tuple[str, str, int, int]]:
    raw = value.split(":") if value else []
    if len(raw) % 3:
        raise ValueError("invalid EXTXYZ Properties declaration")
    result: list[tuple[str, str, int, int]] = []
    offset = 0
    for index in range(0, len(raw), 3):
        width = int(raw[index + 2])
        result.append((raw[index], raw[index + 1], width, offset))
        offset += width
    return result


def _inventory_payload(inventory: Gap20Inventory) -> dict[str, Any]:
    payload = asdict(inventory)
    payload["label_fields"] = sorted(inventory.label_fields)
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
