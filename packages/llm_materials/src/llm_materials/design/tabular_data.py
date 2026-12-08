"""Prepare v2 tabular snapshots while preserving source and projection identities."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from llm_materials.knowledge.contracts import ArtifactRef, canonical_sha256

from .contracts import DatasetSnapshotV2, DesignRowV2
from .data import normalize_property, pointer, read_ref
from .representation import (
    check_composition,
    encode_features,
    summarize_training_coverage,
    unit_total,
)

_PURPOSES = ("train", "validation", "calibration", "test")
_RECORD_LINES = {"application/jsonl", "application/x-ndjson", "application/ndjson"}


def _export_records(ref, root):
    if ref.media_type in _RECORD_LINES:
        lines = ref.resolve(root).read_text(encoding="utf-8").splitlines()
        return [(json.loads(line), {"line": i}) for i, line in enumerate(lines, 1) if line.strip()]
    raw = read_ref(ref, root)
    if not isinstance(raw, list):
        raise ValueError("complete export records array or JSONL required; not a query summary")
    return [(record, {"pointer": f"/{i}"}) for i, record in enumerate(raw)]


def _composition_features(row, spec, mapping):
    contract = spec["composition_spec"]
    if row.composition_basis != contract["basis"]:
        return ["composition_basis_mismatch"]
    scale = unit_total(row.composition_basis, row.composition_unit)
    present = [amount for amount in row.composition.values() if amount is not None]
    tolerance = contract["tolerance"] * scale / contract["total"]
    if any(not 0 <= amount <= scale for amount in present):
        return ["invalid_original_composition"]
    original_total = math.fsum(present)
    if original_total > scale + tolerance or (
        row.composition_complete and abs(original_total - scale) > tolerance
    ):
        return ["invalid_original_composition_total"]
    if row.projected_composition is not None:
        if check_composition(row.projected_composition, spec):
            return ["invalid_projected_composition"]
        projected = row.projected_composition
    else:
        # This scaling is semantically valid only for same-basis fractions/percentages.
        factor = contract["total"] / scale
        conversions = mapping.get("composition_unit_conversions", {})
        if factor != 1 and conversions.get(row.composition_unit) != factor:
            return ["composition_conversion_not_declared"]
        projected = {
            name: None if amount is None else amount * factor
            for name, amount in row.composition.items()
        }
    for feature in spec["feature_specs"]:
        if feature["role"] != "composition":
            continue
        name = feature["name"]
        component = feature.get("component") or name
        amount = projected.get(component)
        if amount is None or abs(row.model_features[name] - amount) > contract["tolerance"]:
            return [f"composition_feature_mismatch:{name}"]
    return []


def _row_issues(row, task, spec, mapping):
    reasons = []
    if row.origin == "prediction":
        reasons.append("prediction_is_not_training_evidence")
    if row.domain != task.objective.target_domain:
        reasons.append("target_domain_mismatch")
    if row.unit != task.objective.unit:
        reasons.append("property_unit_mismatch")
    if row.value_semantics != "point" or row.value is None:
        reasons.append("no_scalar_label")
    conditions = row.quality.get("conditions", {})
    if not isinstance(conditions, dict):
        raise ValueError("quality.conditions must be an object")
    if row.temperature_K is not None:
        if "temperature_K" in conditions and conditions["temperature_K"] != row.temperature_K:
            raise ValueError("temperature condition differs from source temperature")
        conditions = {**conditions, "temperature_K": row.temperature_K}
    if any(conditions.get(k) != v or k not in conditions for k, v in task.fixed_conditions.items()):
        reasons.append("fixed_conditions_mismatch")
    temperatures = task.objective.temperatures_K
    if temperatures and conditions.get("temperature_K") not in temperatures:
        reasons.append("temperature_outside_objective")
    try:
        encode_features([row.model_dump(mode="json")], spec)
    except ValueError:
        return [*reasons, "missing_unexpected_or_invalid_feature"]
    reasons.extend(_composition_features(row, spec, mapping))
    for feature in spec["feature_specs"]:
        name = feature["name"]
        if feature["role"] == "condition":
            value = conditions.get(name)
            if type(value) not in (int, float) or value != row.model_features[name]:
                reasons.append(f"condition_feature_mismatch:{name}")
    return reasons


def _tabular_splits(rows, split_spec, evaluation_mode):
    if not isinstance(split_spec, dict) or set(split_spec) - {"groups"}:
        raise ValueError("tabular split requires explicit groups or an empty functional_fit spec")
    target = {row.group_id for row in rows}
    supplied = split_spec.get("groups")
    if supplied is None:
        if evaluation_mode != "functional_fit":
            raise ValueError("grouped evaluation requires explicit split groups")
        supplied = {"train": sorted(target)}
    if not isinstance(supplied, dict) or set(supplied) - set(_PURPOSES):
        raise ValueError("invalid split group purposes")
    groups = {name: supplied.get(name, []) for name in _PURPOSES}
    if any(
        not isinstance(part, list) or any(type(x) is not str for x in part)
        for part in groups.values()
    ):
        raise ValueError("split groups must be lists of group IDs")
    flat = [group for part in groups.values() for group in part]
    if len(set(flat)) != len(flat) or set(flat) != target:
        raise ValueError("overlap or missing target group")
    if evaluation_mode == "functional_fit":
        if any(groups[part] for part in _PURPOSES[1:]):
            raise ValueError("functional_fit cannot claim held-out evaluation groups")
    elif not groups["train"] or not groups["test"]:
        raise ValueError("grouped evaluation requires distinct train and test groups")
    row_ids = {
        name: [row.row_id for row in rows if row.group_id in part] for name, part in groups.items()
    }
    row_ids["source_train"] = []
    return {
        "groups": groups,
        "row_ids": row_ids,
        "test_sha256": canonical_sha256({"groups": groups["test"], "rows": row_ids["test"]}),
        "source_excluded_groups": sorted(set(flat) - set(groups["train"])),
        "evaluation_mode": evaluation_mode,
    }


def _read_tabular_snapshot(destination, identity, root):
    old = json.loads((destination / "snapshot.json").read_text(encoding="utf-8"))
    if old["request_sha256"] != identity:
        raise ValueError("immutable dataset output conflict")
    snapshot = DatasetSnapshotV2.model_validate(old["snapshot"])
    for ref in (
        snapshot.task_ref,
        snapshot.mapping_ref,
        *snapshot.source_refs,
        snapshot.rows_ref,
        snapshot.split_ref,
        snapshot.split_spec_ref,
        snapshot.coverage_ref,
        snapshot.transform_ref,
        snapshot.excluded_ref,
        snapshot.training_coverage_ref,
        snapshot.search_constraints_ref,
    ):
        ref.resolve(root)
    return snapshot


def prepare_tabular_dataset(request, task, *, project_root: Path) -> DatasetSnapshotV2:
    root = project_root.resolve()
    destination = (root / request.output_prefix).resolve()
    if destination == root or not destination.is_relative_to(root):
        raise ValueError("dataset output escapes project")
    identity = canonical_sha256(request.model_dump(mode="json"))
    if destination.exists():
        return _read_tabular_snapshot(destination, identity, root)

    mapping = read_ref(request.mapping_ref, root)
    split_spec = read_ref(request.split_spec_ref, root)
    spec = task.representation.model_dump(mode="json")
    rows = []
    seen = {}
    underlying_groups = {}
    source_refs = {ref.relative_path: ref for ref in request.export_refs}
    for ref in request.export_refs:
        for record, locator in _export_records(ref, root):
            if not isinstance(record, dict):
                raise ValueError("each export record must be an object")
            values = dict(mapping.get("defaults", {}))
            for name, path in mapping.get("fields", {}).items():
                values[name] = pointer(record, path)
            values.update(source_ref=ref, locator=locator)
            row = normalize_property(DesignRowV2.model_validate(values), mapping)
            raw = row.model_dump(mode="json")
            if row.row_id in seen:
                if seen[row.row_id] != raw:
                    raise ValueError("conflicting duplicate row")
                continue
            seen[row.row_id] = raw
            for source in row.derived_from:
                if source_refs.get(source.source_ref.relative_path) != source.source_ref:
                    source.source_ref.resolve(root)
                    source_refs[source.source_ref.relative_path] = source.source_ref
                key = (source.source_ref.sha256, source.record_id)
                group = underlying_groups.setdefault(key, row.group_id)
                if group != row.group_id:
                    raise ValueError("derived rows share an observation across independent groups")
            rows.append(row)

    eligible = []
    excluded = []
    for row in rows:
        reasons = _row_issues(row, task, spec, mapping)
        if reasons:
            excluded.append({"row_id": row.row_id, "reasons": reasons})
        else:
            eligible.append(row)
    if len({row.source_origin or row.origin for row in eligible}) > 1:
        raise ValueError("one source origin per tabular training domain is supported")
    splits = _tabular_splits(eligible, split_spec, task.evaluation_mode)
    training_ids = set(splits["row_ids"]["train"])
    training_coverage = summarize_training_coverage(
        [row.model_dump(mode="json") for row in eligible if row.row_id in training_ids],
        spec,
    )
    source_counts = dict(Counter(row.origin for row in rows))
    coverage = {
        "source_counts": source_counts,
        "independent_groups": len({row.group_id for row in eligible}),
        "eligible_row_ids": [row.row_id for row in eligible],
        "excluded": excluded,
        "conditions_missing": {
            name: sum(
                name not in row.quality.get("conditions", {})
                and not (name == "temperature_K" and row.temperature_K is not None)
                for row in eligible
            )
            for name in task.representation.condition_roles
        },
        "source_formulation_count": len(
            {(row.source_ref.sha256, row.source_record_id) for row in rows}
        ),
        "projection_count": len({canonical_sha256(row.model_features) for row in eligible}),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Publish the snapshot as one directory rename; retry reads only matching content.
    with TemporaryDirectory(prefix=".ds-", dir=destination.parent) as temporary:
        stage = Path(temporary) / "data"
        stage.mkdir()

        def write(name, value):
            raw = (
                json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
            ).encode("utf-8")
            (stage / name).write_bytes(raw)
            return ArtifactRef(
                relative_path=(destination / name).relative_to(root).as_posix(),
                sha256=hashlib.sha256(raw).hexdigest(),
                size_bytes=len(raw),
                media_type="application/json",
            )

        snapshot = DatasetSnapshotV2(
            task_ref=request.task_ref,
            source_refs=tuple(source_refs.values()),
            mapping_ref=request.mapping_ref,
            rows_ref=write("rows.json", [row.model_dump(mode="json") for row in rows]),
            split_ref=write("splits.json", splits),
            split_spec_ref=request.split_spec_ref,
            coverage_ref=write("coverage.json", coverage),
            transform_ref=write("transforms.json", mapping),
            excluded_ref=write("excluded.json", excluded),
            training_coverage_ref=write("training-coverage.json", training_coverage),
            search_constraints_ref=write("search-constraints.json", spec["composition_spec"]),
            raw_rows=len(rows),
            independent_groups=coverage["independent_groups"],
            source_counts=source_counts,
            feature_order=training_coverage["feature_order"],
            evaluation_mode=task.evaluation_mode,
        )
        write(
            "snapshot.json",
            {"request_sha256": identity, "snapshot": snapshot.model_dump(mode="json")},
        )
        try:
            stage.rename(destination)
        except OSError:
            if not destination.exists():
                raise
            return _read_tabular_snapshot(destination, identity, root)
    return snapshot
