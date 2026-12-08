"""Deterministic dataset preparation, preserving raw source evidence.

Mapping ``fields`` maps DesignRow fields to JSON Pointers; ``defaults`` supplies
explicit fixed values. ``quality.conditions`` contains named physical conditions
for exact comparison with DesignTask.fixed_conditions. Missing optional fields
are never imputed. ``group_id`` MUST be an upstream-reviewed dependency-closure
identity shared by related experimental/calculation records (including duplicate
publications and multiple temperatures). This adapter does not infer physical
pairing or merge groups from composition similarity.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from llm_materials.knowledge.contracts import ArtifactRef, canonical_sha256

from .contracts import (
    DatasetRequest,
    DatasetSnapshot,
    DatasetSnapshotV2,
    DesignRow,
    DesignTask,
    TaskV2,
    parse_task,
)


def artifact_ref(path: Path, root: Path) -> ArtifactRef:
    data = path.read_bytes()
    return ArtifactRef(
        relative_path=path.resolve().relative_to(root.resolve()).as_posix(),
        sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
        media_type="application/json",
    )


def read_ref(ref: ArtifactRef, root: Path):
    return json.loads(ref.resolve(root).read_text(encoding="utf-8"))


def pointer(value, path):
    if path == "":
        return value
    if not path.startswith("/"):
        raise ValueError("mapping must use JSON Pointer")
    for token in path[1:].split("/"):
        key = token.replace("~1", "/").replace("~0", "~")
        try:
            value = value[int(key)] if isinstance(value, list) else value[key]
        except (KeyError, IndexError, TypeError, ValueError):
            return None
    return value


def normalize_property(row: DesignRow, mapping: dict) -> DesignRow:
    conversion = mapping.get("unit_conversions", {}).get(row.unit)
    if not conversion:
        return row
    factor = float(conversion["factor"])
    offset = float(conversion.get("offset", 0))
    if not factor > 0:
        raise ValueError("positive unit conversion factor required")
    bounds = None if row.bounds is None else dict(row.bounds)
    if bounds:
        for key in ("lower", "upper"):
            if bounds.get(key) is not None:
                bounds[key] = bounds[key] * factor + offset
    quality = {
        **row.quality,
        "unit_conversion": {
            "original_unit": row.unit,
            "original_value": row.value,
            "original_bounds": row.bounds,
            "factor": factor,
            "offset": offset,
        },
    }
    return type(row).model_validate(
        {
            **row.model_dump(),
            "value": None if row.value is None else row.value * factor + offset,
            "bounds": bounds,
            "unit": conversion["target_unit"],
            "quality": quality,
        }
    )


def make_group_splits(rows, split_spec):
    records = [r.model_dump() if isinstance(r, DesignRow) else r for r in rows]
    ids = [r["row_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate row identity")
    target = sorted({str(r["group_id"]) for r in records if r["origin"] == "experiment"})
    if "groups" in split_spec:
        groups = {k: [str(x) for x in v] for k, v in split_spec["groups"].items()}
    else:
        shuffled = target[:]
        random.Random(split_spec.get("seed", 11)).shuffle(shuffled)
        groups = {}
        start = 0
        for name, count in split_spec.get("counts", {}).items():
            if type(count) is not int or count < 0:
                raise ValueError("invalid split count")
            groups[name] = shuffled[start : start + count]
            start += count
        if start != len(target):
            raise ValueError("split counts must cover all target groups")
    if set(groups) != {"train", "validation", "calibration", "test"}:
        raise ValueError("four split purposes required")
    flat = [g for v in groups.values() for g in v]
    if len(flat) != len(set(flat)) or set(flat) != set(target):
        raise ValueError("overlap or missing target group")
    protected = set(groups["validation"] + groups["calibration"] + groups["test"])
    assignments = {
        name: [
            r["row_id"]
            for r in records
            if r["origin"] == "experiment" and str(r["group_id"]) in values
        ]
        for name, values in groups.items()
    }
    assignments["source_train"] = [
        r["row_id"]
        for r in records
        if r["origin"] == "calculation" and str(r["group_id"]) not in protected
    ]
    return {
        "groups": groups,
        "row_ids": assignments,
        "seed": split_spec.get("seed"),
        "test_sha256": canonical_sha256({"groups": groups["test"], "rows": assignments["test"]}),
        "source_excluded_groups": sorted(protected),
    }


def audit_dataset(rows: tuple[DesignRow, ...], *, task: DesignTask) -> dict:
    missing = Counter()
    origins = Counter()
    methods = Counter()
    temperatures = Counter()
    eligible = []
    excluded = []
    for row in rows:
        origins[row.origin] += 1
        methods[row.method_identity or "unknown"] += 1
        temperatures[str(row.temperature_K)] += 1
        reasons = []
        if set(row.site_fractions) != {site.site_id for site in task.sites}:
            reasons.append("site_identity_mismatch")
        else:
            for site in task.sites:
                fractions = row.site_fractions[site.site_id]
                if set(fractions) != set(site.species):
                    reasons.append("species_identity_mismatch")
                elif any(
                    not lo <= fractions[element] <= hi
                    for element, lo, hi in zip(site.species, site.lower, site.upper, strict=True)
                ):
                    reasons.append("composition_outside_task")
        for key in ("temperature_K", "unit", "method_identity"):
            if getattr(row, key) is None:
                missing[key] += 1
                reasons.append("missing_" + key)
        conditions = row.quality.get("conditions", {})
        for key, expected in task.fixed_conditions.items():
            if not isinstance(conditions, dict) or key not in conditions:
                reasons.append("missing_fixed_condition:" + key)
            elif conditions[key] != expected:
                reasons.append("different_fixed_condition:" + key)
        if row.origin in ("prediction", "derived"):
            reasons.append("not_observed_label")
        if row.value_semantics != "point" or row.value is None:
            reasons.append("not_scalar_label")
        if row.unit != task.objective.unit:
            reasons.append("unit_not_comparable")
        if row.domain != task.objective.target_domain and row.origin == "experiment":
            reasons.append("different_target_domain")
        if reasons:
            excluded.append({"row_id": row.row_id, "reasons": reasons})
        else:
            eligible.append(row.row_id)
    exp = {r.group_id for r in rows if r.origin == "experiment"}
    sim = {r.group_id for r in rows if r.origin == "calculation"}
    subsets = {}
    for row in rows:
        if row.row_id in eligible:
            key = (row.origin, row.domain, row.unit, row.method_identity)
            subsets.setdefault(key, []).append(row.row_id)
    return {
        "same_method_subsets": [
            {
                "origin": key[0],
                "domain": key[1],
                "unit": key[2],
                "method_identity": key[3],
                "row_ids": ids,
            }
            for key, ids in sorted(subsets.items())
        ],
        "grouping_policy": "explicit_upstream_dependency_closure_id",
        "raw_rows": len(rows),
        "independent_groups": len({r.group_id for r in rows}),
        "source_counts": dict(origins),
        "method_counts": dict(methods),
        "temperature_counts": dict(temperatures),
        "missing_counts": dict(missing),
        "missing_rates": {k: v / len(rows) for k, v in missing.items()} if rows else {},
        "cross_source_group_candidates": len(exp & sim),
        "pairing_verified": False,
        "eligible_row_ids": eligible,
        "excluded": excluded,
    }


def prepare_dataset(
    request: DatasetRequest, *, project_root: Path
) -> DatasetSnapshot | DatasetSnapshotV2:
    root = project_root.resolve()
    task = parse_task(read_ref(request.task_ref, root))
    if isinstance(task, TaskV2):
        from .tabular_data import prepare_tabular_dataset

        return prepare_tabular_dataset(request, task, project_root=root)
    mapping = read_ref(request.mapping_ref, root)
    spec = read_ref(request.split_spec_ref, root)
    destination = (root / request.output_prefix).resolve()
    if not destination.is_relative_to(root):
        raise ValueError("dataset output escapes project")
    rows = []
    seen = {}
    for ref in request.export_refs:
        raw = read_ref(ref, root)
        if not isinstance(raw, list):
            raise ValueError("complete export records array required; not a query summary")
        for index, record in enumerate(raw):
            values = dict(mapping.get("defaults", {}))
            for name, path in mapping.get("fields", {}).items():
                values[name] = pointer(record, path)
            for required in ("row_id", "group_id", "source_record_id", "domain", "origin"):
                if values.get(required) is None:
                    raise ValueError("mapping lacks " + required)
            values.update(source_ref=ref, locator={"pointer": "/" + str(index)})
            values["missing_fields"] = tuple(
                sorted(
                    set(values.get("missing_fields", ()))
                    | {
                        key
                        for key in ("temperature_K", "value", "unit", "method_identity")
                        if values.get(key) is None
                    }
                )
            )
            row = normalize_property(DesignRow.model_validate(values), mapping)
            if row.row_id in seen:
                if seen[row.row_id] != row.model_dump():
                    raise ValueError("conflicting duplicate row")
                continue
            seen[row.row_id] = row.model_dump()
            rows.append(row)
    coverage = audit_dataset(tuple(rows), task=task)
    eligible = [r for r in rows if r.row_id in set(coverage["eligible_row_ids"])]
    splits = make_group_splits(eligible, spec)
    identity = canonical_sha256(request.model_dump(mode="json"))
    if destination.exists():
        manifest = destination / "snapshot.json"
        old = json.loads(manifest.read_text(encoding="utf-8"))
        if old["request_sha256"] != identity:
            raise ValueError("immutable dataset output conflict")
        snapshot = DatasetSnapshot.model_validate(old["snapshot"])
        for ref in (
            snapshot.rows_ref,
            snapshot.split_ref,
            snapshot.coverage_ref,
            snapshot.transform_ref,
            snapshot.excluded_ref,
        ):
            ref.resolve(root)
        return snapshot
    destination.mkdir(parents=True)

    def write(name, value):
        p = destination / name
        p.write_text(
            json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return artifact_ref(p, root)

    refs = {
        "rows_ref": write("rows.json", [r.model_dump(mode="json") for r in rows]),
        "split_ref": write("splits.json", splits),
        "coverage_ref": write("coverage.json", coverage),
        "transform_ref": write("transforms.json", mapping),
        "excluded_ref": write("excluded.json", coverage["excluded"]),
    }
    snapshot = DatasetSnapshot(
        task_ref=request.task_ref,
        source_refs=request.export_refs,
        mapping_ref=request.mapping_ref,
        raw_rows=len(rows),
        independent_groups=coverage["independent_groups"],
        source_counts=coverage["source_counts"],
        **refs,
    )
    write(
        "snapshot.json", {"request_sha256": identity, "snapshot": snapshot.model_dump(mode="json")}
    )
    return snapshot
