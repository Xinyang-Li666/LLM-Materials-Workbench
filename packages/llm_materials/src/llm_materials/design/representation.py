"""Deterministic tabular representation shared by host and frozen worker."""

from __future__ import annotations

import math

_UNITS = {
    "mass_fraction": ("kg/kg", "wt.%"),
    "atomic_fraction": ("atom/atom", "at.%"),
    "mole_fraction": ("mol/mol", "mol%"),
    "volume_fraction": ("m3/m3", "vol.%"),
}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def unit_total(basis, unit):
    """Return the declared fraction scale without converting composition basis."""
    fraction, percent = _UNITS[basis]
    if unit in ("1", fraction):
        return 1.0
    if unit == percent:
        return 100.0
    raise ValueError(f"composition unit {unit!r} is incompatible with {basis}")


def validate_representation(spec):
    composition = spec["composition_spec"]
    components = tuple(composition["ordered_components"])
    features = spec["feature_specs"]
    names = tuple(feature["name"] for feature in features)
    balance = composition.get("balance_component")
    total = composition["total"]
    tolerance = composition["tolerance"]
    bounds = composition["search_bounds"]
    if not components or len(set(components)) != len(components):
        raise ValueError("composition components must be unique")
    if balance is not None and balance not in components:
        raise ValueError("balance component must be declared")
    if total not in (1, 100) or not 0 < tolerance <= total * 1e-6:
        raise ValueError("invalid composition total or roundoff tolerance")
    if not names or len(set(names)) != len(names):
        raise ValueError("feature names must be unique")
    free = set(components) - {balance}
    if not free or not free <= set(bounds) <= set(components):
        raise ValueError("search bounds must cover every free component")
    for lower, upper in bounds.values():
        if not 0 <= lower <= upper <= total:
            raise ValueError("invalid composition search bounds")
    full_bounds = [bounds.get(component, (0, total)) for component in components]
    if not (
        math.fsum(lo for lo, _ in full_bounds) <= total + tolerance
        and math.fsum(hi for _, hi in full_bounds) >= total - tolerance
    ):
        raise ValueError("search bounds cannot satisfy the composition total")
    coordinates = []
    condition_names = set()
    for feature in features:
        if feature["role"] == "composition":
            component = feature.get("component") or feature["name"]
            if component not in components or component in coordinates:
                raise ValueError("composition feature must map to one unique declared component")
            if unit_total(composition["basis"], feature["unit"]) != total:
                raise ValueError("composition feature unit must match the declared total")
            coordinates.append(component)
        else:
            if feature.get("component") is not None:
                raise ValueError("condition feature cannot identify a composition component")
            condition_names.add(feature["name"])
    if not coordinates:
        raise ValueError("at least one composition feature is required")
    if condition_names != {
        name for name, role in spec["condition_roles"].items() if role == "feature"
    }:
        raise ValueError("condition feature roles must match declared feature names")
    return spec


def encode_features(rows, spec):
    """Encode named finite model features in the frozen order."""
    names = [feature["name"] for feature in spec["feature_specs"]]
    matrix = []
    for row in rows:
        values = row["model_features"]
        if set(values) != set(names) or any(not _number(values[n]) for n in names):
            raise ValueError("missing, unexpected, or invalid model feature")
        matrix.append([float(values[name]) for name in names])
    return matrix


def check_composition(composition, spec, *, search=False):
    """Check the represented composition, separately from raw source coverage."""
    contract = spec["composition_spec"]
    components = contract["ordered_components"]
    total = contract["total"]
    tolerance = contract["tolerance"]
    if set(composition) != set(components):
        return [{"code": "composition_components_mismatch"}]
    invalid = [
        {"code": "invalid_component_amount", "component": name}
        for name, value in composition.items()
        if not _number(value) or not 0 <= value <= total
    ]
    if invalid:
        return invalid
    if abs(math.fsum(composition.values()) - total) > tolerance:
        return [{"code": "composition_total_mismatch", "required_total": total}]
    if not search:
        return []
    return [
        {"code": "outside_search_bounds", "component": name, "lower": lo, "upper": hi}
        for name, (lo, hi) in contract["search_bounds"].items()
        if not lo - tolerance <= composition[name] <= hi + tolerance
    ]


def prediction_features(rows, spec):
    """Verify declared features against observed inputs before scoring."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("nonempty prediction row array required")
    matrix = encode_features(rows, spec)
    composition_spec = spec["composition_spec"]
    for row in rows:
        basis = row["composition_basis"]
        if basis != composition_spec["basis"]:
            raise ValueError("prediction composition basis differs from task")
        total = unit_total(basis, row["composition_unit"])
        factor = composition_spec["total"] / total
        tolerance = composition_spec["tolerance"]
        composition = row["composition"]
        status = row["composition_status"]
        if not composition or set(composition) != set(status):
            raise ValueError("prediction composition reporting status must cover the input")
        for name, amount in composition.items():
            if status[name] == "not_reported":
                valid = amount is None
            elif status[name] == "explicit_zero":
                valid = _number(amount) and amount == 0
            else:
                valid = status[name] == "reported" and _number(amount) and 0 < amount <= total
            if not valid:
                raise ValueError("prediction composition disagrees with its reporting status")
        if math.fsum(x for x in composition.values() if x is not None) * factor > (
            composition_spec["total"] + tolerance
        ):
            raise ValueError("prediction composition exceeds its declared total")
        for feature in spec["feature_specs"]:
            name = feature["name"]
            value = row["model_features"][name]
            if feature["role"] == "composition":
                amount = composition.get(feature.get("component") or name)
                if amount is None or abs(amount * factor - value) > tolerance:
                    raise ValueError(f"feature {name} does not match composition")
            elif row.get("conditions", {}).get(name) != value:
                raise ValueError(f"feature {name} does not match the declared condition")
    return matrix


def summarize_training_coverage(rows, spec):
    names = [feature["name"] for feature in spec["feature_specs"]]
    matrix = encode_features(rows, spec)
    ranges = (
        {
            name: {"minimum": min(column), "maximum": max(column)}
            for name, column in zip(names, zip(*matrix, strict=True), strict=True)
        }
        if matrix
        else {}
    )
    return {
        "feature_order": names,
        "ranges": ranges,
        "training_row_count": len(matrix),
    }
