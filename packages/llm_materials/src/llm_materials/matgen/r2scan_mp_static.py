"""LLM-MatGen integration for the R2SCAN Materials Project channel."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from typing import Any

LIGHT_ELEMENTS = frozenset({"B", "C", "N", "O"})
APPROVED_ELEMENTS = ("Ti", "Zr", "Hf", "V", "Nb", "Ta", "Cr", "Mo", "W", "B", "C", "N", "O")
MP_PLANNING_TARGETS = {1: 200, 2: 900, 3: 650, 4: 250}


class HullStratum(StrEnum):
    LOW = "le_0.05"
    MID = "0.05_to_0.20"
    HIGH = "0.20_to_0.50"

    @classmethod
    def from_energy(cls, value: float) -> HullStratum | None:
        if value < 0 or value > 0.50:
            return None
        if value <= 0.05:
            return cls.LOW
        if value <= 0.20:
            return cls.MID
        return cls.HIGH


@dataclass(frozen=True)
class MPCandidate:
    material_id: str
    formula: str
    chemsys: str
    n_elements: int
    n_sites: int
    energy_above_hull: float
    spacegroup_number: int
    volume_per_atom: float

    @property
    def stratum(self) -> HullStratum:
        result = HullStratum.from_energy(self.energy_above_hull)
        if result is None:
            raise ValueError("candidate is outside the approved hull range")
        return result


def exact_stratum_targets(quota: int) -> dict[HullStratum, int]:
    low = quota * 60 // 100
    mid = quota * 30 // 100
    return {
        HullStratum.LOW: low,
        HullStratum.MID: mid,
        HullStratum.HIGH: quota - low - mid,
    }


def select_reserve_candidates(
    candidates: Iterable[MPCandidate],
    *,
    target: int,
) -> list[MPCandidate]:
    """Select a deterministic, chemical-system-balanced reserve list."""
    unique = {item.material_id: item for item in candidates}
    grouped: dict[str, deque[MPCandidate]] = {}
    for chemsys, values in _group_by_chemsys(unique.values()).items():
        grouped[chemsys] = deque(sorted(values, key=_candidate_rank))
    selected: list[MPCandidate] = []
    systems = sorted(grouped)
    while len(selected) < target and systems:
        remaining: list[str] = []
        for chemsys in systems:
            queue = grouped[chemsys]
            if queue and len(selected) < target:
                selected.append(queue.popleft())
            if queue:
                remaining.append(chemsys)
        systems = remaining
    return selected


def _group_by_chemsys(
    candidates: Iterable[MPCandidate],
) -> dict[str, list[MPCandidate]]:
    grouped: dict[str, list[MPCandidate]] = defaultdict(list)
    for item in candidates:
        grouped[item.chemsys].append(item)
    return dict(grouped)


def _candidate_rank(item: MPCandidate) -> tuple[object, ...]:
    elements = frozenset(item.chemsys.split("-"))
    return (
        not bool(elements & LIGHT_ELEMENTS),
        item.formula,
        item.spacegroup_number,
        item.energy_above_hull,
        item.volume_per_atom,
        item.material_id,
    )


def collect_mp_static(*, config_path: Path, output_root: Path) -> dict[str, Any]:
    """Collect the approved MP channel through LLM-MatGen's MP boundary."""
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output_root}")
    output_root.mkdir(parents=True)
    status_path = output_root / "stage-status.json"
    _write_json(status_path, {"status": "running", "channel": "mp_static"})
    try:
        result = _collect_mp_static(config_path=config_path, output_root=output_root)
    except Exception as exc:
        _write_json(
            status_path,
            {"status": "failed", "channel": "mp_static", "error_type": type(exc).__name__},
        )
        raise
    _write_json(status_path, {"status": "completed", "channel": "mp_static", **result})
    return result


def _collect_mp_static(*, config_path: Path, output_root: Path) -> dict[str, Any]:
    from llm_matgen.io.readers import read_structure
    from llm_matgen.sources.mp import MPCollector
    from llm_matgen.utils.structure import structure_sha256
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.io.vasp.inputs import Poscar

    config = json.loads(config_path.read_text(encoding="utf-8"))
    api_key = config["external_services"]["materials_project"]["api_key"]
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("Materials Project credential is not configured")
    collector = MPCollector(api_key=api_key, max_attempts=1)
    candidates = _query_candidates(collector)
    raw_path = output_root / "raw_manifest.jsonl"
    _write_jsonl(raw_path, (_candidate_payload(item) for item in candidates))

    structures = _query_structures(
        collector, [item.material_id for item in candidates]
    )
    selected: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    structures_root = output_root / "structures"
    failures: list[dict[str, str]] = []
    for candidate in candidates:
        structure = structures.get(candidate.material_id)
        reason = _structure_rejection_reason(structure)
        if reason is not None:
            failures.append({"material_id": candidate.material_id, "reason": reason})
            continue
        assert structure is not None
        destination = structures_root / str(candidate.n_elements) / f"{candidate.material_id}.vasp"
        destination.parent.mkdir(parents=True, exist_ok=True)
        Poscar(structure).write_file(destination)
        restored = read_structure(destination, fmt="poscar")
        original_hash = structure_sha256(structure)
        restored_hash = structure_sha256(restored)
        if original_hash != restored_hash and not StructureMatcher().fit(
            structure, restored
        ):
            destination.unlink(missing_ok=True)
            failures.append(
                {"material_id": candidate.material_id, "reason": "poscar-roundtrip"}
            )
            continue
        if restored_hash in seen_hashes:
            destination.unlink(missing_ok=True)
            failures.append(
                {"material_id": candidate.material_id, "reason": "duplicate-hash"}
            )
            continue
        seen_hashes.add(restored_hash)
        selected.append(
            {
                **_candidate_payload(candidate),
                "stratum": candidate.stratum.value,
                "structure_hash": restored_hash,
                "format": "poscar",
                "poscar_sha256": sha256(destination.read_bytes()).hexdigest(),
                "poscar_ref": destination.relative_to(output_root).as_posix(),
            }
        )
    selected_path = output_root / "selected_manifest.jsonl"
    _write_jsonl(selected_path, selected)
    _write_jsonl(output_root / "rejections.jsonl", failures)
    counts = _audit_counts(selected)
    total_bytes = sum(path.stat().st_size for path in output_root.rglob("*") if path.is_file())
    if total_bytes > 4 * 1024**3:
        raise RuntimeError("MP output exceeded the approved 4 GiB limit")
    summary = {
        "selected_count": len(selected),
        "raw_candidate_count": len(candidates),
        "downloaded_structure_count": len(structures),
        "rejection_count": len(failures),
        "counts": counts,
        "planning_targets": {str(key): value for key, value in MP_PLANNING_TARGETS.items()},
        "planning_target_total": sum(MP_PLANNING_TARGETS.values()),
        "planning_target_shortfall": sum(MP_PLANNING_TARGETS.values()) - len(selected),
        "selected_manifest_sha256": sha256(selected_path.read_bytes()).hexdigest(),
        "raw_manifest_sha256": sha256(raw_path.read_bytes()).hexdigest(),
        "output_bytes": total_bytes,
    }
    _write_json(output_root / "summary.json", summary)
    return summary


def _query_candidates(collector: Any) -> list[MPCandidate]:
    fields = [
        "material_id",
        "formula_pretty",
        "energy_above_hull",
        "symmetry",
        "nsites",
        "volume",
        "elements",
        "nelements",
    ]
    by_id: dict[str, MPCandidate] = {}
    for n_elements in MP_PLANNING_TARGETS:
        systems = [
            "-".join(sorted(values))
            for values in combinations(APPROVED_ELEMENTS, n_elements)
        ]
        for start in range(0, len(systems), 40):
            batch = systems[start : start + 40]
            documents = collector.execute(
                lambda client, selected=batch: list(
                    client.materials.summary.search(
                        chemsys=selected,
                        energy_above_hull=(0.0, 0.50),
                        num_sites=(1, 59),
                        deprecated=False,
                        include_gnome=False,
                        fields=fields,
                        chunk_size=1000,
                        num_chunks=None,
                    )
                )
            )
            for document in documents:
                item = _candidate_from_document(document)
                if item is not None and item.n_elements == n_elements:
                    by_id[item.material_id] = item
    return sorted(by_id.values(), key=lambda item: item.material_id)


def _query_structures(collector: Any, material_ids: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    fields = ["material_id", "structure"]
    for start in range(0, len(material_ids), 100):
        batch = material_ids[start : start + 100]
        documents = collector.execute(
            lambda client, selected=batch: list(
                client.materials.summary.search(
                    material_ids=selected,
                    fields=fields,
                    chunk_size=100,
                    num_chunks=None,
                )
            )
        )
        for document in documents:
            result[str(document.material_id)] = document.structure
    return result


def _candidate_from_document(document: Any) -> MPCandidate | None:
    try:
        elements = tuple(sorted(str(item) for item in document.elements))
        energy = float(document.energy_above_hull)
        n_sites = int(document.nsites)
        n_elements = int(document.nelements)
        if not set(elements).issubset(APPROVED_ELEMENTS) or n_sites > 80:
            return None
        if HullStratum.from_energy(energy) is None:
            return None
        symmetry = document.symmetry
        return MPCandidate(
            material_id=str(document.material_id),
            formula=str(document.formula_pretty),
            chemsys="-".join(elements),
            n_elements=n_elements,
            n_sites=n_sites,
            energy_above_hull=energy,
            spacegroup_number=int(symmetry.number),
            volume_per_atom=float(document.volume) / n_sites,
        )
    except (AttributeError, TypeError, ValueError, ZeroDivisionError):
        return None


def _structure_rejection_reason(structure: Any | None) -> str | None:
    if structure is None:
        return "missing-structure"
    if not structure.is_ordered:
        return "partial-occupancy"
    if len(structure) >= 60:
        return "too-many-atoms"
    elements = {str(item) for item in structure.composition.elements}
    if not elements.issubset(APPROVED_ELEMENTS):
        return "element-outside-scope"
    return None


def _candidate_payload(item: MPCandidate) -> dict[str, Any]:
    return {
        "material_id": item.material_id,
        "formula": item.formula,
        "chemsys": item.chemsys,
        "n_elements": item.n_elements,
        "n_sites": item.n_sites,
        "energy_above_hull": item.energy_above_hull,
        "spacegroup_number": item.spacegroup_number,
        "volume_per_atom": item.volume_per_atom,
    }


def _audit_counts(selected: list[dict[str, Any]]) -> dict[str, Any]:
    by_n = {str(value): 0 for value in MP_PLANNING_TARGETS}
    by_stratum = {item.value: 0 for item in HullStratum}
    for item in selected:
        by_n[str(item["n_elements"])] += 1
        by_stratum[str(item["stratum"])] += 1
    return {"by_n_elements": by_n, "by_stratum": by_stratum}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, values: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
