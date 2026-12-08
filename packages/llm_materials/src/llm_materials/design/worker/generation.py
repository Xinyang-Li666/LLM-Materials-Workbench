"""Thin Probaforms/SciPy candidate calls; no hidden evaluation or execution."""

from __future__ import annotations

import math
from contextlib import suppress


def search_points(score, *, seed, max_calls, bounds):
    from scipy.optimize import differential_evolution

    if type(max_calls) is not int or not 1 <= max_calls <= 4096:
        raise ValueError("invalid proxy budget")
    points = []

    class BudgetReached(Exception):
        pass

    def objective(x):
        if len(points) >= max_calls:
            raise BudgetReached
        value = float(score(x))
        if not math.isfinite(value):
            raise ValueError("nonfinite proxy score")
        points.append((x.tolist(), value))
        return value

    with suppress(BudgetReached):
        differential_evolution(
            objective, bounds=bounds, maxiter=127, popsize=16, polish=False, seed=seed
        )
    return [x for x, value in sorted(points, key=lambda item: item[1])], len(points)


def propose(request, *, input_root, output_root):
    import hashlib
    import json

    import joblib
    import numpy as np
    from learning import predict_bundle
    from protocol import file_ref, read_ref, write_json
    from scipy.stats import qmc
    from sklearn.preprocessing import StandardScaler

    spec = read_ref(request["proposal_ref"], input_root)
    task = read_ref(request["task_ref"], input_root)
    dataset = read_ref(request["dataset_ref"], input_root)
    rows = read_ref(dataset["rows_ref"], input_root)
    splits = read_ref(dataset["split_ref"], input_root)
    manifest = read_ref(spec["model_ref"], input_root)
    environment = read_ref(request["environment_ref"], input_root)
    environment["sha256"] = request["environment_ref"]["sha256"]
    if (
        manifest["training_domain"] != spec["domain"]
        or spec["domain"] != task["objective"]["target_domain"]
    ):
        raise ValueError("prediction domain mismatch")
    sites = task["sites"]
    if len(sites) != 2 or any(len(s["species"]) != 2 for s in sites):
        raise ValueError("first release requires two binary sites")
    T = spec["temperature_K"]
    if T not in task["objective"]["temperatures_K"]:
        raise ValueError("temperature outside task")
    bounds = [
        (max(s["lower"][-1], 1 - s["upper"][0]), min(s["upper"][-1], 1 - s["lower"][0]))
        for s in sites
    ]
    limit = spec["max_proposals"]
    keep = min(spec["max_candidates"], limit // 2)
    if keep < 1:
        raise ValueError("proposal budget requires scoring and final verification")
    initial_budget = limit - keep
    raw_proposals = initial_budget
    rejected_count = 0

    def features(row):
        return [row["site_fractions"][s["site_id"]][s["species"][-1]] for s in sites] + [
            row["temperature_K"]
        ]

    training_ids = set(splits["row_ids"]["train"])
    train = np.asarray([features(row) for row in rows if row["row_id"] in training_ids])
    if not len(train):
        raise ValueError("no target training features")
    scaling = StandardScaler().fit(train)
    calls = 0

    def predict(points):
        nonlocal calls
        points = np.asarray(points, float)
        calls += len(points)
        if calls > limit:
            raise ValueError("proxy budget exceeded")
        return predict_bundle(
            manifest,
            np.column_stack([points, np.full(len(points), T)]),
            environment=environment,
            project_root=input_root,
        )

    def score(value):
        objective = task["objective"]
        if objective["direction"] == "min":
            return float(value)
        if objective["direction"] == "max":
            return -float(value)
        return max(objective["lower"] - value, 0, value - objective["upper"])

    generator_manifest = None
    if spec["route"] == "search":
        points, raw_proposals = search_points(
            lambda x: score(predict([x])["mean"][0]),
            seed=spec["seed"],
            max_calls=initial_budget,
            bounds=bounds,
        )
    elif spec["route"] == "random":
        power = math.ceil(math.log2(initial_budget))
        raw = qmc.Sobol(2, scramble=True, seed=spec["seed"]).random_base2(power)[:initial_budget]
        raw = np.asarray(bounds)[:, 0] + raw * (np.asarray(bounds)[:, 1] - np.asarray(bounds)[:, 0])
        values = predict(raw)["mean"]
        points = [raw[i].tolist() for i in np.argsort([score(v) for v in values])]
    elif spec["route"] == "cvae":
        import torch
        from probaforms.models.cvae import CVAE

        torch.set_num_threads(2)
        torch.manual_seed(spec["seed"])
        if spec.get("generator_ref"):
            generator_manifest = read_ref(spec["generator_ref"], input_root)
            if (
                generator_manifest.get("status") != "collected"
                or generator_manifest["environment_sha256"] != request["environment_ref"]["sha256"]
                or generator_manifest["task_sha256"] != request["task_ref"]["sha256"]
            ):
                raise ValueError("uncollected or mismatched generator")
            read_ref(generator_manifest["model_ref"], input_root, binary=True)
            from protocol import resolve

            state = joblib.load(
                resolve(generator_manifest["model_ref"]["relative_path"], input_root)
            )
        else:
            source_ids = set(splits["row_ids"]["source_train"])
            source = [r for r in rows if r["row_id"] in source_ids]
            domains = {r["domain"] for r in source}
            if len(domains) != 1 or not source:
                raise ValueError("single simulation generator domain required")
            xx = np.asarray([features(r)[:2] for r in source])
            cc = np.asarray([[r["temperature_K"], r["value"]] for r in source])
            cs = StandardScaler().fit(cc)
            model = CVAE(
                latent_dim=2, hidden=(32, 16), batch_size=32, n_epochs=100, lr=0.001, verbose=0
            ).fit(xx, cs.transform(cc))
            state = dict(
                model=model,
                condition_scaler=cs,
                label_quantiles=np.quantile(cc[:, 1], [0.05, 0.95]).tolist(),
                training_domain=next(iter(domains)),
            )
            joblib.dump(state, output_root / "generator.joblib")
            generator_manifest = dict(
                schema_version="material-design-generator/1.0",
                status="uncollected",
                model_ref=file_ref(output_root / "generator.joblib", input_root),
                environment_sha256=request["environment_ref"]["sha256"],
                task_sha256=request["task_ref"]["sha256"],
                dataset_sha256=request["dataset_ref"]["sha256"],
                training_domain=state["training_domain"],
                seed=spec["seed"],
                epochs=100,
            )
            write_json(output_root / "generator-manifest.json", generator_manifest)
        labels = np.linspace(*state["label_quantiles"], initial_budget)
        condition = state["condition_scaler"].transform(
            np.column_stack([np.full(initial_budget, T), labels])
        )
        raw = state["model"].sample(condition)
        valid = np.isfinite(raw).all(axis=1)
        for j, (lo, hi) in enumerate(bounds):
            valid &= (raw[:, j] >= lo - 1e-10) & (raw[:, j] <= hi + 1e-10)
        rejected_count = int((~valid).sum())
        raw = np.clip(raw[valid], np.asarray(bounds)[:, 0], np.asarray(bounds)[:, 1])
        if len(raw):
            values = predict(raw)["mean"]
            points = [raw[i].tolist() for i in np.argsort([score(v) for v in values])]
        else:
            points = []
    else:
        raise ValueError("unknown proposal route")
    selected = []
    seen = set()
    for point in points:
        key = tuple(round(v, 10) for v in point)
        if key not in seen:
            selected.append(point)
            seen.add(key)
        if len(selected) == keep:
            break
    candidates = []
    final = predict(selected) if selected else None
    for i, point in enumerate(selected):
        composition = {
            s["site_id"]: {s["species"][0]: 1 - point[j], s["species"][1]: point[j]}
            for j, s in enumerate(sites)
        }
        conditions = {**task["fixed_conditions"], "temperature_K": T}
        identity = hashlib.sha256(
            json.dumps(
                dict(site_fractions=composition, domain=spec["domain"], conditions=conditions),
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        feature = np.asarray(point + [T])
        distance = float(
            np.min(
                np.linalg.norm(
                    scaling.transform(train) - scaling.transform(feature[None, :]), axis=1
                )
            )
        )
        std = None if final.get("std") is None else float(final["std"][i])
        interval = None if final.get("interval") is None else final["interval"][i]
        candidates.append(
            dict(
                candidate_id=identity,
                site_fractions=composition,
                domain=spec["domain"],
                conditions=conditions,
                route=spec["route"],
                model_refs=[spec["model_ref"]],
                predicted_mean=float(final["mean"][i]),
                predicted_std=std,
                interval=interval,
                uncertainty_kind=final["uncertainty_kind"],
                training_distance=distance,
                feasibility="unknown",
                reasons=["physical_stability_not_verified"],
                validation_state="insufficient_evidence",
                pending_action_refs=[],
            )
        )
    write_json(output_root / "candidates.json", candidates)
    return write_json(
        output_root / "generation.json",
        dict(
            route=spec["route"],
            seed=spec["seed"],
            proxy_calls=calls,
            proposal_limit=limit,
            raw_proposals=raw_proposals,
            rejected_count=rejected_count,
            candidate_count=len(candidates),
            candidates_ref=file_ref(output_root / "candidates.json", input_root),
            generator_manifest=generator_manifest,
            domain=spec["domain"],
            generator_condition_policy="source_5_95_quantile" if spec["route"] == "cvae" else None,
        ),
    )
