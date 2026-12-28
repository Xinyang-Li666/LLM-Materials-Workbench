"""Validate complete records snapshots from the host's already verified byte reader."""

from collections.abc import Callable
from hashlib import sha256
import math
from pathlib import Path

from harness.services.workbench_material_sources import _load


_SOURCES = {
    "thermal-conductivity": (
        "perovskite-thermal", "热导率（实验与理论）",
        ["temperature", "thermal_conductivity", "linear_expansion_avg", "kappa_nominal",
         "kappa_actual", "kappa_lattice_derived"],
    ),
    "alcu-aging-hardness": (
        "alcu-aging", "铝铜合金时效硬度",
        ["cu_wt_pct", "aging_temperature", "aging_time", "vickers_hardness"],
    ),
    "ablation-experiments": (
        "uhc-ablation", "烧蚀实验汇总", ["temperature", "linear_rate", "mass_rate", "mass_rate_area"],
    ),
}

_KINDS = {
    "literature_observation": "experiment", "project_experiment": "experiment",
    "composition_summary": "theory", "llm_mc_calculation": "theory", "mp_calculation": "theory",
}

# Distribution v1 deliberately freezes the column semantics independently of UI upgrades.
_COLUMNS = {
    "thermal_conductivity": ("W/(m·K)", "reported_thermal_conductivity"),
    "linear_expansion_avg": ("10^-6/K", "mean_linear_expansion"),
    "kappa_nominal": ("W/(m·K)", "reported_nominal_window"),
    "kappa_actual": ("W/(m·K)", "reported_centered_actual_temperature_window"),
    "kappa_lattice_derived": ("W/(m·K)", "lattice_component_from_experiment"),
    "vickers_hardness": ("HV", "reported_vickers"),
    "aging_time": ("h", "aging_condition"),
    "aging_temperature": ("°C", "aging_condition"),
    "linear_rate": ("mm/s", "length_per_time"),
    "mass_rate": ("mg/s", "mass_per_time"),
    "mass_rate_area": ("mg/(cm²·s)", "mass_per_area_time"),
}


def _require(ok):
    if not ok:
        raise ValueError("invalid private material snapshot")


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _records(dataset, rows, fields):
    _require(isinstance(rows, list) and rows)
    seen = set()
    for row in rows:
        _require(isinstance(row, dict))
        rid = row["record_id"]
        _require(_text(rid) and rid not in seen)
        seen.add(rid)
        _require(_text(row["source_snapshot_id"]) and _text(row["source_record_locator"]["pointer"]))
        kind = row["record_kind"]
        _require(_KINDS[kind] == row["observation_kind"])
        _require(dataset == "thermal-conductivity" or row["observation_kind"] == "experiment")
        _require(row.get("review_state") in {
            None, "completed", "source_validated", "project_working_dataset", "legacy_literature",
        })
        _require(not any(row.get(k) for k in ("candidate", "is_candidate", "candidate_only")))
        for key in ("status", "review_status", "publication_status", "state"):
            _require(key not in row or row[key] in ("completed", "published", "accepted", "approved"))
        identity, props = row["material_identity"], row["properties"]
        _require(isinstance(identity, dict) and identity and isinstance(props, dict))
        if "paired_source" in row:
            _require(isinstance(row["paired_source"], dict))
        if dataset == "alcu-aging-hardness":
            _require("vickers_hardness" in props)
        elif dataset == "thermal-conductivity":
            _require("thermal_conductivity" in props)
        elif not props:
            # December exports preserve 13 unquantified legacy observations.
            _require({"source_material", "source_test", "quality"} <= identity.keys())
        for key in ("temperature_K", "composition_Cu_wt_pct"):
            _require(identity.get(key) is None or _number(identity[key]))
        for name, prop in props.items():
            _require(name in fields)
            expected_unit, basis = _COLUMNS[name]
            _require(isinstance(prop, dict) and prop["basis"] == basis)
            value, unit = prop["raw_value"], prop["unit"]
            if value is None:
                _require(prop["shape"] == "missing" and unit in (None, expected_unit))
                _require(name not in ("vickers_hardness", "thermal_conductivity"))
            else:
                _require(_number(value) and prop.get("shape", "point") == "point")
                # Keep legacy missing units missing. No conversion or inference.
                _require(unit == expected_unit or (
                    unit is None and kind == "composition_summary"
                    and name in ("kappa_actual", "kappa_nominal")
                ))


def validate(root: Path, read: Callable[[str], bytes]) -> list[dict]:
    """Return workbench pins only after all three distributed sources pass."""
    sources = []
    for dataset, (topic, label, fields) in _SOURCES.items():
        prefix = f"databases/{dataset}/"
        metadata = read(prefix + "material-source.json")
        body = read(prefix + "records.json")
        digest = sha256(body).hexdigest()
        expected = {
            "id": dataset, "workspace_id": "llm-materials", "topic_id": topic,
            "label": label, "topic_label": label, "fields": fields, "adapter": "records",
            "path": "records.json", "sha256": digest, "version": "v-" + digest[:16],
        }
        try:
            source = _load(metadata.decode("utf-8"))
            _require(source == expected)
            _records(dataset, _load(body.decode("utf-8")), fields)
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
            raise ValueError(f"invalid private material snapshot: {dataset}") from None
        sources.append(dict(source, root=str(root / dataset)))
    return sources
