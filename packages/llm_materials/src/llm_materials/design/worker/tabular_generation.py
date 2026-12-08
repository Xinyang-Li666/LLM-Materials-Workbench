"""Frozen tabular proposal worker and per-row applicability evidence."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from decimal import ROUND_HALF_EVEN, Decimal

if __package__:
    from ..representation import check_composition, encode_features, unit_total
    from .protocol import file_ref, read_ref, resolve, write_json
else:
    from protocol import file_ref, read_ref, resolve, write_json
    from representation import check_composition, encode_features, unit_total


def _digest(raw):
    return hashlib.sha256(
        json.dumps(
            raw, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def _row_conditions(row):
    return row.get("conditions", row.get("quality", {}).get("conditions", {}))


def prediction_assessments(
    inputs,
    *,
    task,
    dataset,
    training_rows,
    training_coverage,
    model_manifest,
    model_ref,
    execution_action_id,
):
    """Attach training-only coverage and evidence to each prediction or score."""
    import numpy as np
    from scipy.spatial.distance import cdist
    from sklearn.preprocessing import StandardScaler

    representation = task["representation"]
    features = representation["feature_specs"]
    order = [item["name"] for item in features]
    if order != training_coverage["feature_order"]:
        raise ValueError("training coverage feature order differs")
    X = np.asarray(encode_features(inputs, representation), dtype=float)
    training = np.asarray(encode_features(training_rows, representation), dtype=float)
    transform = model_manifest.get("transforms")
    if transform:
        scales = np.asarray(transform["scale"], dtype=float)
        if scales.shape != (len(order),) or not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("invalid frozen training scales")
    else:
        scales = StandardScaler().fit(training).scale_
    distances = cdist(X / scales, training / scales, metric="euclidean")
    component_spec = representation["composition_spec"]
    modeled_components = {
        item.get("component") or item["name"] for item in features if item["role"] == "composition"
    }
    balance = component_spec.get("balance_component")
    represented_components = modeled_components | ({balance} if balance else set())
    evaluation = model_manifest.get("evaluation", {})
    evaluation_status = evaluation.get("status", "not_evaluated")
    if dataset["evaluation_mode"] == "functional_fit" or evaluation_status not in (
        "evaluated",
        "not_evaluated",
    ):
        evaluation_status = "not_evaluated"
    out = []
    for row, point, distance in zip(inputs, X, distances, strict=True):
        composition = row.get("composition") or {}
        status = row.get("composition_status") or {}
        unreported = {
            component
            for component in set(component_spec["ordered_components"])
            | set(composition)
            | set(status)
            if status.get(component) == "not_reported" or composition.get(component) is None
        }
        unmodeled = set(composition) - unreported - represented_components
        checks = {}
        for name, value in zip(order, point, strict=True):
            bounds = training_coverage["ranges"][name]
            lo, hi = bounds["minimum"], bounds["maximum"]
            relation = (
                "below_training_minimum"
                if value < lo
                else "above_training_maximum"
                if value > hi
                else "within_training_range"
            )
            checks[name] = {"value": float(value), **bounds, "status": relation}
        conditions = _row_conditions(row)
        gaps = {name for name in representation["condition_roles"] if conditions.get(name) is None}
        gaps |= {
            name
            for name, expected in task.get("fixed_conditions", {}).items()
            if conditions.get(name) != expected
        }
        index = int(np.argmin(distance))
        nearest = training_rows[index]
        outside = any(item["status"] != "within_training_range" for item in checks.values())
        out.append(
            {
                "value_kind": "model_prediction",
                "intended_use": (
                    "functional_score"
                    if dataset["evaluation_mode"] == "functional_fit"
                    else "prediction"
                ),
                "modeled_features": order,
                "unmodeled_components": sorted(unmodeled),
                "unreported_components": sorted(unreported),
                "coverage_status": (
                    "outside_training_feature_range"
                    if outside
                    else "within_marginal_training_ranges"
                ),
                "per_feature_range_check": checks,
                "combination_coverage": "not_assessed",
                "condition_gaps": sorted(gaps),
                "label_definition": task["label_definition"],
                "evaluation_status": evaluation_status,
                "evaluation_ref": model_manifest.get("evaluation_ref"),
                "uncertainty_kind": "none",
                "uncertainty_ref": None,
                "training_coverage_ref": dataset.get("training_coverage_ref"),
                "search_constraints_ref": dataset.get("search_constraints_ref"),
                "dataset_ref": model_manifest.get("dataset_ref"),
                "task_sha256": model_manifest.get("task_sha256"),
                "model_ref": model_ref,
                "training_execution_ref": model_manifest.get("collection_ref"),
                "execution_action_id": execution_action_id,
                "nearest_training_record": {
                    "row_id": nearest["row_id"],
                    "group_id": nearest["group_id"],
                    "source_record_id": nearest["source_record_id"],
                    "source_ref": nearest.get("source_ref"),
                    "locator": nearest.get("locator", {}),
                    "distance": float(distance[index]),
                    "metric": "training_standardized_euclidean",
                },
            }
        )
    return out


def comparable_composition(row, representation):
    """Express source or projected coordinates on the task's declared composition scale."""
    spec = representation["composition_spec"]
    if row.get("projected_composition") is not None:
        return row["projected_composition"]
    if row.get("composition_basis") != spec["basis"]:
        return {}
    values = row.get("composition", {})
    unit = row.get("composition_unit")
    if not unit:
        return values
    factor = spec["total"] / unit_total(spec["basis"], unit)
    return {name: value * factor if value is not None else None for name, value in values.items()}


def _selection_key(composition, components, decimals):
    return tuple(round(composition[name], decimals) for name in components)


def _candidate_input(point, *, components, dependent, conditions, representation, decimals):
    composition_spec = representation["composition_spec"]
    if decimals is not None:
        quantum = Decimal(1).scaleb(-decimals)
        values = [Decimal(str(x)).quantize(quantum, rounding=ROUND_HALF_EVEN) for x in point]
        total = Decimal(str(composition_spec["total"]))
    else:
        values, total = list(point), composition_spec["total"]
    composition = dict(zip(components, map(float, values), strict=True))
    composition[dependent] = float(total - sum(values))
    return {
        "composition": composition,
        "composition_basis": composition_spec["basis"],
        "composition_status": {
            name: "explicit_zero" if value == 0 else "reported"
            for name, value in composition.items()
        },
        "conditions": conditions,
        "model_features": {
            item["name"]: (
                composition[item.get("component") or item["name"]]
                if item["role"] == "composition"
                else conditions.get(item["name"])
            )
            for item in representation["feature_specs"]
        },
    }


def _emit_cvae(request, spec, inputs, labels, *, components, input_root, output_root):
    import joblib
    import numpy as np
    import torch
    from probaforms.models.cvae import CVAE
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

    requested_keys = {
        "environment_sha256": request["environment_ref"]["sha256"],
        "task_sha256": request["task_ref"]["sha256"],
        "dataset_sha256": request["dataset_ref"]["sha256"],
        "training_domain": spec["domain"],
        "components": components,
    }
    torch.set_num_threads(request["limits"]["max_threads"])
    torch.set_num_interop_threads(request["limits"]["max_threads"])
    torch.manual_seed(spec["seed"])
    manifest = None
    if not labels or not all(
        type(value) in (int, float) and math.isfinite(value) for value in labels
    ):
        raise ValueError("CVAE requires finite target-domain training labels")
    target = spec["target_value"]
    if not min(labels) <= target <= max(labels):
        raise ValueError("CVAE condition outside observed training-label range")
    if spec.get("generator_ref"):
        manifest = read_ref(spec["generator_ref"], input_root)
        if manifest.get("status") != "collected" or any(
            manifest.get(key) != value for key, value in requested_keys.items()
        ):
            raise ValueError("uncollected or mismatched tabular generator")
        model_ref = manifest["model_ref"]
        read_ref(model_ref, input_root, binary=True)
        checkpoint = resolve(model_ref["relative_path"], input_root)
    else:
        scaler = MinMaxScaler().fit(inputs)
        conditions = StandardScaler().fit(np.asarray(labels)[:, None])
        model = CVAE(
            latent_dim=2, hidden=(32, 16), batch_size=8, n_epochs=100, lr=0.001, verbose=0
        ).fit(scaler.transform(inputs), conditions.transform(np.asarray(labels)[:, None]))
        losses = [float(value) for value in model.loss_history]
        if len(losses) != 100 or not all(map(math.isfinite, losses)):
            raise ValueError("incomplete or nonfinite generator loss")
        checkpoint = output_root / "generator.joblib"
        joblib.dump(
            {"model": model, "feature_scaler": scaler, "condition_scaler": conditions},
            checkpoint,
        )
        write_json(output_root / "generator-loss.json", {"losses": losses})
        manifest = {
            "schema_version": "material-design-generator/2.0",
            "status": "uncollected",
            "model_ref": file_ref(checkpoint, input_root),
            **requested_keys,
            "seed": spec["seed"],
            "epochs": 100,
        }
    state = joblib.load(checkpoint)
    if type(state["model"]) is not CVAE:
        raise ValueError("unexpected generator checkpoint identity")
    torch.manual_seed(spec["seed"])
    start = time.perf_counter_ns()
    condition = state["condition_scaler"].transform(
        np.full((spec["max_proposals"], 1), target, dtype=float)
    )
    with torch.no_grad():
        scaled = state["model"].sample(condition)
    raw = state["feature_scaler"].inverse_transform(np.asarray(scaled, dtype=float))
    return raw, manifest, time.perf_counter_ns() - start


def _raw_issues(point, bounds):
    if not all(map(math.isfinite, point)):
        return "nonfinite"
    if any(not lo <= value <= hi for value, (lo, hi) in zip(point, bounds, strict=True)):
        return "outside_raw_bounds"
    return None


def _not_finite_json(point):
    return [float(x) if math.isfinite(x) else None for x in point]


def _objective_score(value, objective):
    if objective["direction"] == "min":
        return value
    if objective["direction"] == "max":
        return -value
    return max(objective["lower"] - value, 0, value - objective["upper"])


def propose(request, *, input_root, output_root):
    """Run bounded CVAE sampling or Sobol from an immutable table and predictor."""
    import numpy as np
    from learning import predict_bundle
    from scipy.stats import qmc

    spec = read_ref(request["proposal_ref"], input_root)
    task = read_ref(request["task_ref"], input_root)
    dataset = read_ref(request["dataset_ref"], input_root)
    rows = read_ref(dataset["rows_ref"], input_root)
    splits = read_ref(dataset["split_ref"], input_root)
    coverage = read_ref(dataset["training_coverage_ref"], input_root)
    read_ref(dataset["search_constraints_ref"], input_root)
    manifest = read_ref(spec["model_ref"], input_root)
    environment = read_ref(request["environment_ref"], input_root)
    environment["sha256"] = request["environment_ref"]["sha256"]
    domain = spec["domain"]
    if domain != task["objective"]["target_domain"] or domain != manifest["training_domain"]:
        raise ValueError("prediction domain mismatch")
    representation = task["representation"]
    feature_order = [s["name"] for s in representation["feature_specs"]]
    if feature_order != dataset["feature_order"] or feature_order != manifest["feature_order"]:
        raise ValueError("prediction feature order differs")
    composition_spec = representation["composition_spec"]
    coordinates = list(composition_spec["ordered_components"])
    dependent = composition_spec.get("balance_component") or coordinates[-1]
    components = [name for name in coordinates if name != dependent]
    if not components:
        raise ValueError("candidate representation has no independent composition coordinates")
    bounds = [composition_spec["search_bounds"][name] for name in components]
    conditions = dict(spec["conditions"])
    for name, value in task.get("fixed_conditions", {}).items():
        if name in conditions and conditions[name] != value:
            raise ValueError("proposal fixed condition differs from task")
        conditions[name] = value
    temperatures = task["objective"].get("temperatures_K") or []
    if temperatures and conditions.get("temperature_K") not in temperatures:
        raise ValueError("proposal temperature is outside the declared objective")
    selected_ids = set(splits["row_ids"]["train"])
    training = [row for row in rows if row["row_id"] in selected_ids and row["domain"] == domain]
    if not training or len(training) != len(selected_ids):
        raise ValueError("proposal requires matching target-domain training rows")
    decimals = spec.get("rounding_decimals")
    identity_decimals = decimals if decimals is not None else 12

    def coordinates_of(row):
        composition = comparable_composition(row, representation)
        if all(composition.get(name) is not None for name in components):
            return _selection_key(composition, components, identity_decimals)
        return None

    protected_ids = {
        row_id
        for role in ("validation", "calibration", "test")
        for row_id in splits["row_ids"].get(role, ())
    }
    known = {
        coordinates_of(row)
        for row in rows
        if row.get("origin") == "experiment"
        or row.get("source_origin") == "experiment"
        or row["row_id"] in selected_ids | protected_ids
    }
    if spec.get("known_compositions_ref"):
        declared = read_ref(spec["known_compositions_ref"], input_root)
        if declared["composition_basis"] != composition_spec["basis"]:
            raise ValueError("known compositions use a different composition basis")
        for composition in declared["compositions"]:
            if check_composition(composition, representation):
                raise ValueError("invalid known composition")
            known.add(_selection_key(composition, components, identity_decimals))
    previous = set()
    if spec.get("previous_candidates_ref"):
        previous_batch = read_ref(spec["previous_candidates_ref"], input_root)
        if (
            previous_batch["task_ref"] != request["task_ref"]
            or previous_batch["dataset_ref"] != request["dataset_ref"]
        ):
            raise ValueError("previous candidates belong to a different task or dataset")
        previous.update(
            coordinates_of(row)
            for row in read_ref(previous_batch["candidates_ref"], input_root)
            if row["route"] != spec["route"]
        )
    limit = spec["max_proposals"]
    route = spec["route"]
    generator = None
    if route == "random":
        bounds_array = np.asarray(bounds, dtype=float)
        start = time.perf_counter_ns()
        unit = qmc.Sobol(len(components), scramble=True, seed=spec["seed"]).random_base2(
            math.ceil(math.log2(limit))
        )[:limit]
        raw = bounds_array[:, 0] + unit * (bounds_array[:, 1] - bounds_array[:, 0])
        elapsed = time.perf_counter_ns() - start
    elif route == "cvae":
        inputs = np.asarray(
            [
                [comparable_composition(r, representation)[name] for name in components]
                for r in training
            ],
            dtype=float,
        )
        if not np.isfinite(inputs).all():
            raise ValueError("CVAE training composition requires finite coordinates")
        raw, generator, elapsed = _emit_cvae(
            request,
            spec,
            inputs,
            [r["value"] for r in training],
            components=components,
            input_root=input_root,
            output_root=output_root,
        )
    else:
        raise ValueError("unsupported tabular proposal route")
    if raw.shape != (limit, len(components)):
        raise ValueError("proposal shape differs from requested limit")
    proposals = []
    seen = set()
    accepted = []
    for index, point in enumerate(raw.tolist()):
        status = _raw_issues(point, bounds)
        record = {"proposal_index": index, "raw_coordinates": _not_finite_json(point)}
        if status is None:
            candidate = _candidate_input(
                point,
                components=components,
                dependent=dependent,
                conditions=conditions,
                representation=representation,
                decimals=decimals,
            )
            record["composition"] = candidate["composition"]
            issues = check_composition(candidate["composition"], representation, search=True)
            key = coordinates_of(candidate)
            if issues:
                status = "invalid_composition"
            elif key in known:
                status = "known_coordinate"
            elif key in seen:
                status = "duplicate_within_route"
            elif key in previous:
                status = "duplicate_cross_route"
            else:
                status = "accepted"
                accepted.append((index, candidate))
            if not issues:
                seen.add(key)
        record["status"] = status
        proposals.append(record)
    counts = Counter(row["status"] for row in proposals)
    samples = accepted[: spec["max_proxy_evaluations"]]
    selected = []
    if samples:
        features = np.asarray(
            encode_features([candidate for _, candidate in samples], representation)
        )
        prediction = predict_bundle(
            manifest, features, environment=environment, project_root=input_root
        )
        values = prediction["mean"]
        if len(values) != len(samples) or not all(map(math.isfinite, values)):
            raise ValueError("candidate prediction output differs from evaluation budget")
        ordered = sorted(
            range(len(samples)),
            key=lambda index: (_objective_score(values[index], task["objective"]), index),
        )[: spec["max_candidates"]]
        chosen = [samples[index][1] for index in ordered]
        assessments = prediction_assessments(
            chosen,
            task=task,
            dataset=dataset,
            training_rows=training,
            training_coverage=coverage,
            model_manifest=manifest,
            model_ref=spec["model_ref"],
            execution_action_id=request["action_id"],
        )
        for index, candidate, assessment in zip(ordered, chosen, assessments, strict=True):
            composition = candidate["composition"]
            context = {
                "composition": composition,
                "composition_basis": candidate["composition_basis"],
                "domain": domain,
                "conditions": conditions,
            }
            selected.append(
                {
                    "schema_version": "material-design-candidate/2.0",
                    "candidate_id": _digest(context),
                    **context,
                    "route": route,
                    "model_refs": [spec["model_ref"]],
                    "predicted_mean": float(values[index]),
                    "uncertainty_kind": "none",
                    "training_distance": assessment["nearest_training_record"]["distance"],
                    "feasibility": "unknown",
                    "reasons": ["physical_stability_not_verified"],
                    "validation_state": "insufficient_evidence",
                    "pending_action_refs": [],
                    "assessment": assessment,
                }
            )
    raw_ref = file_ref(write_json(output_root / "raw-proposals.json", proposals), input_root)
    candidates_ref = file_ref(write_json(output_root / "candidates.json", selected), input_root)
    return write_json(
        output_root / "generation.json",
        {
            "schema_version": "material-design-generation/2.0",
            "route": route,
            "seed": spec["seed"],
            "domain": domain,
            "proxy_calls": len(samples),
            "proposal_limit": limit,
            "raw_proposals": limit,
            "rejected_count": limit - len(accepted),
            "candidate_count": len(selected),
            "proposal_counts": {
                "raw": limit,
                "legal": sum(
                    counts[key]
                    for key in (
                        "known_coordinate",
                        "duplicate_within_route",
                        "duplicate_cross_route",
                        "accepted",
                    )
                ),
                "known_coordinate": counts["known_coordinate"],
                "duplicate_within_route": counts["duplicate_within_route"],
                "duplicate_cross_route": (
                    counts["duplicate_cross_route"] if spec.get("previous_candidates_ref") else None
                ),
                "legal_new": len(accepted),
                "scored": len(samples),
                "retained": len(selected),
            },
            "generation_elapsed_ns": elapsed if elapsed > 0 else None,
            "generation_timing": "measured" if elapsed > 0 else "below_resolution",
            "candidates_ref": candidates_ref,
            "raw_proposals_ref": raw_ref,
            "generator_manifest": generator,
            "generator_condition_policy": "target_domain_observed_labels"
            if route == "cvae"
            else None,
            "generator_condition_value": spec.get("target_value") if route == "cvae" else None,
        },
    )
