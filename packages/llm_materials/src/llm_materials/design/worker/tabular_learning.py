"""Frozen table worker using the existing CPU execution protocol."""

from pathlib import Path

import joblib
import numpy as np
from protocol import file_ref, read_ref, resolve, write_json
from representation import encode_features, prediction_features
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


def fit_suite(request, *, input_root, output_root):
    task = read_ref(request["task_ref"], input_root)
    snapshot = read_ref(request["dataset_ref"], input_root)
    rows = read_ref(snapshot["rows_ref"], input_root)
    split = read_ref(snapshot["split_ref"], input_root)["row_ids"]
    by_id = {row["row_id"]: row for row in rows}
    train = [by_id[key] for key in split["train"]]
    test = [by_id[key] for key in split["test"]]
    domain = task["objective"]["target_domain"]
    specs = request["model_specs"]
    if len(specs) != 1 or specs[0] != {
        "method_id": "ridge",
        "parameters": {"alpha": 10},
        "training_domain": domain,
        "transform_policy": "train_only",
    }:
        raise ValueError("unsupported tabular learning recipe")
    if not train or any(row["domain"] != domain for row in train + test):
        raise ValueError("training or evaluation domain mismatch")
    mode = task["evaluation_mode"]
    if mode == "grouped_evaluation" and not test:
        raise ValueError("grouped evaluation requires test data")
    if mode == "functional_fit" and any(
        split[name] for name in ("test", "validation", "calibration")
    ):
        raise ValueError("functional fit cannot claim held-out groups")
    X = np.asarray(encode_features(train, task["representation"]), float)
    y = np.asarray([row["value"] for row in train], float)
    if not np.isfinite(y).all():
        raise ValueError("training requires finite point labels")
    model = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(X, y)
    result = {"status": "not_evaluated", "mode": mode, "domain": domain}
    if mode == "grouped_evaluation":
        test_X = encode_features(test, task["representation"])
        weights = compute_sample_weight("balanced", [row["group_id"] for row in test])
        result = dict(
            result,
            status="evaluated",
            test_group_count=len({r["group_id"] for r in test}),
            MAE=float(
                mean_absolute_error(
                    [row["value"] for row in test],
                    model.predict(test_X),
                    sample_weight=weights,
                )
            ),
            method="held_out_groups_equal_weight",
        )
    output = Path(output_root)
    model_path = output / "ridge.joblib"
    joblib.dump(model, model_path)
    restored = joblib.load(model_path)
    if not np.array_equal(restored.predict(X), model.predict(X)):
        raise ValueError("reloaded model predictions differ")
    transform = model.named_steps["standardscaler"]
    manifest = dict(
        schema_version="material-design-worker-model/1.0",
        method_id="ridge",
        status="worker_completed_not_collected",
        model_ref=file_ref(model_path, input_root),
        environment_sha256=request["environment_ref"]["sha256"],
        dataset_sha256=request["dataset_ref"]["sha256"],
        task_sha256=request["task_ref"]["sha256"],
        training_domain=domain,
        parameters={"alpha": 10},
        feature_order=snapshot["feature_order"],
        transforms=dict(mean=transform.mean_.tolist(), scale=transform.scale_.tolist()),
        split_ref=snapshot["split_ref"],
        evaluation=result,
        model_reload_verified=True,
    )
    return write_json(
        output / "evaluation.json",
        dict(
            schema_version="material-design-worker-evaluation/1.0",
            models=[manifest],
            evaluation={"ridge": result},
        ),
    )


def predict_bundle(model_manifest, X, *, environment, project_root):
    if (
        model_manifest.get("status") != "collected"
        or model_manifest["environment_sha256"] != environment["sha256"]
        or model_manifest["method_id"] != "ridge"
    ):
        raise ValueError("model provenance, environment or recipe differs")
    ref = model_manifest["model_ref"]
    read_ref(ref, project_root, binary=True)
    model = joblib.load(resolve(ref["relative_path"], project_root))
    mean = model.predict(np.asarray(X, float))
    if not np.isfinite(mean).all():
        raise ValueError("nonfinite prediction")
    return dict(
        mean=mean.tolist(),
        std=None,
        interval=None,
        uncertainty_kind="none",
        domain=model_manifest["training_domain"],
    )


def predict_request(request, *, input_root, output_root):
    from generation import prediction_assessments

    task = read_ref(request["task_ref"], input_root)
    snapshot = read_ref(request["dataset_ref"], input_root)
    rows = read_ref(request["features_ref"], input_root)
    X = prediction_features(rows, task["representation"])
    train_ids = set(read_ref(snapshot["split_ref"], input_root)["row_ids"]["train"])
    train_rows = [
        row for row in read_ref(snapshot["rows_ref"], input_root) if row["row_id"] in train_ids
    ]
    coverage = read_ref(snapshot["training_coverage_ref"], input_root)
    results = []
    for ref in request["model_refs"]:
        manifest = read_ref(ref, input_root)
        if manifest["feature_order"] != snapshot["feature_order"]:
            raise ValueError("model feature order differs from dataset")
        result = predict_bundle(
            manifest,
            X,
            environment={"sha256": request["environment_ref"]["sha256"]},
            project_root=input_root,
        )
        result["assessments"] = prediction_assessments(
            rows,
            task=task,
            dataset=snapshot,
            training_rows=train_rows,
            training_coverage=coverage,
            model_manifest=manifest,
            model_ref=ref,
            execution_action_id=request["action_id"],
        )
        results.append(result)
    return write_json(Path(output_root) / "predictions.json", results)
