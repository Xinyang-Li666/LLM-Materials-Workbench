"""CPU library calls and explicit preprocessing; no hidden scientific algorithm."""

import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path

import joblib
import numpy as np
from mapie.regression import SplitConformalRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

try:
    from .protocol import file_ref, learning_recipe, read_ref, resolve, selected_rows, write_json
except ImportError:
    from protocol import file_ref, learning_recipe, read_ref, resolve, selected_rows, write_json


def weights(model):
    return hashlib.sha256(
        b"".join(a.tobytes() for a in model.coefs_ + model.intercepts_)
    ).hexdigest()


def mlp(seed):
    return MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="tanh",
        solver="adam",
        alpha=0.001,
        batch_size=32,
        learning_rate_init=0.001,
        warm_start=True,
        max_iter=10,
        tol=0,
        n_iter_no_change=1000,
        early_stopping=False,
        random_state=seed,
    )


def gp(seed):
    return GaussianProcessRegressor(
        kernel=ConstantKernel() * Matern(nu=2.5) + WhiteKernel(noise_level_bounds=(1e-8, 1e1)),
        normalize_y=True,
        alpha=1e-8,
        n_restarts_optimizer=0,
        random_state=seed,
    )


def blocks(model, X, y, epochs, Xval=None, yval=None):
    best = None
    loss = float("inf")
    for _ in range(epochs // 10):
        model.fit(X, y)
        if Xval is not None:
            error = float(np.mean(np.abs(model.predict(Xval) - yval)))
            if error < loss:
                loss = error
                best = copy.deepcopy(model)
    return best if best is not None else model


class Predictor(RegressorMixin, BaseEstimator):
    def __init__(self, model, x_scaler, y_scaler=None, source=None):
        self.model = model
        self.x_scaler = x_scaler
        self.y_scaler = y_scaler
        self.source = source

    def __sklearn_is_fitted__(self):
        return True

    def fit(self, X, y):
        raise RuntimeError("prefit adapter must not refit")

    def predict(self, X):
        y = self.model.predict(self.x_scaler.transform(X))
        if self.y_scaler is not None:
            y = self.y_scaler.inverse_transform(y[:, None]).ravel()
        if self.source is not None:
            y = y + self.source.predict(X)
        return y


def feature_matrix(rows, task):
    sites = task["sites"]
    if len(sites) != 2 or any(len(s["species"]) != 2 for s in sites):
        raise ValueError("first adapter requires two binary sites")
    X = np.asarray(
        [
            [r["site_fractions"][s["site_id"]][s["species"][-1]] for s in sites]
            + [r["temperature_K"]]
            for r in rows
        ],
        float,
    )
    if not np.isfinite(X).all():
        raise ValueError("nonfinite features")
    return X


def fit_suite(request, *, input_root, output_root):
    root = Path(input_root)
    out = Path(output_root)
    seed = request["seed"]
    task = read_ref(request["task_ref"], root)
    snapshot = read_ref(request["dataset_ref"], root)
    rows = read_ref(snapshot["rows_ref"], root)
    splits = read_ref(snapshot["split_ref"], root)
    rows = selected_rows(rows, splits)
    for ref in snapshot["source_refs"]:
        read_ref(ref, root, binary=True)
    names = [m["method_id"] for m in request["model_specs"]]
    supported = {
        "dummy_mean",
        "gp",
        "hist_gradient_boosting",
        "mlp_scratch",
        "mlp_transfer",
        "delta_gp",
    }
    if not names or set(names) - supported:
        raise ValueError("unsupported learning method")
    recipes = {
        specification["method_id"]: learning_recipe(
            specification["method_id"], seed, specification.get("parameters", {})
        )
        for specification in request["model_specs"]
    }

    ids = {r["row_id"]: i for i, r in enumerate(rows)}
    idx = {
        name: np.asarray([ids[x] for x in values], int)
        for name, values in splits["row_ids"].items()
    }
    X = feature_matrix(rows, task)
    y = np.asarray([r["value"] if r["value"] is not None else np.nan for r in rows], float)
    if any(not np.isfinite(y[v]).all() for v in idx.values()):
        raise ValueError("training splits contain missing labels")
    tr, va, te = (idx[k] for k in ("train", "validation", "test"))
    if len(tr) == 0 or len(va) == 0:
        raise ValueError("training and validation required")
    sx = StandardScaler().fit(X[tr])
    sy = StandardScaler().fit(y[tr, None])
    models = {}
    lineage = {}
    factories = {
        "dummy_mean": lambda: DummyRegressor(),
        "gp": lambda: gp(seed),
        "hist_gradient_boosting": lambda: HistGradientBoostingRegressor(
            max_iter=100,
            max_leaf_nodes=7,
            min_samples_leaf=5,
            l2_regularization=1,
            early_stopping=False,
            random_state=seed,
        ),
    }
    for name in names:
        if name in factories:
            models[name] = Predictor(factories[name]().fit(sx.transform(X[tr]), y[tr]), sx)
        elif name == "mlp_scratch":
            models[name] = Predictor(
                blocks(
                    mlp(seed),
                    sx.transform(X[tr]),
                    sy.transform(y[tr, None]).ravel(),
                    200,
                    sx.transform(X[va]),
                    sy.transform(y[va, None]).ravel(),
                ),
                sx,
                sy,
            )
    if {"mlp_transfer", "delta_gp"} & set(names):
        ix = idx.get("source_train", [])
        if len(ix) == 0:
            raise ValueError("source data required")
        ssx = StandardScaler().fit(X[ix])
        ssy = StandardScaler().fit(y[ix, None])
        source = blocks(mlp(seed), ssx.transform(X[ix]), ssy.transform(y[ix, None]).ravel(), 200)
        parent = Predictor(source, ssx, ssy)
        parent_hash = weights(source)
        joblib.dump(parent, out / "source.joblib")
        if "mlp_transfer" in names:
            child = copy.deepcopy(source)
            initial = weights(child)
            transfer_recipe = recipes["mlp_transfer"]
            child.set_params(learning_rate_init=transfer_recipe["learning_rate_init"])
            child = blocks(
                child,
                ssx.transform(X[tr]),
                ssy.transform(y[tr, None]).ravel(),
                transfer_recipe["adaptation_epochs"],
                ssx.transform(X[va]),
                ssy.transform(y[va, None]).ravel(),
            )
            models["mlp_transfer"] = Predictor(child, ssx, ssy)
            lineage["mlp_transfer"] = dict(
                parent_parameter_sha256=parent_hash,
                initial_parameter_sha256=initial,
                adapted_parameter_sha256=weights(child),
                source_scaler_frozen=True,
                learning_rate=transfer_recipe["learning_rate_init"],
                adaptation_epochs=transfer_recipe["adaptation_epochs"],
                optimizer_reset_per_block=True,
                parent_model_ref=file_ref(out / "source.joblib", root),
            )
        if "delta_gp" in names:
            residual = y[tr] - parent.predict(X[tr])
            models["delta_gp"] = Predictor(
                gp(seed).fit(sx.transform(X[tr]), residual), sx, source=parent
            )
            lineage["delta_gp"] = dict(
                parent_parameter_sha256=parent_hash,
                residual_definition="experiment-source_prediction",
                source_error_not_removed=True,
            )
    evaluation = {}
    manifests = []
    test_weights = compute_sample_weight("balanced", [rows[i]["group_id"] for i in te])
    calibration = idx["calibration"]
    calibration = calibration[X[calibration, 2] == 1000]
    if len(set(rows[i]["group_id"] for i in calibration)) != len(calibration):
        raise ValueError("calibration groups are not independent")
    for name, model in models.items():
        prediction = model.predict(X[te])
        evaluation[name] = dict(
            mean=prediction.tolist(),
            MAE=float(mean_absolute_error(y[te], prediction, sample_weight=test_weights)),
            domain=task["objective"]["target_domain"],
            lineage=lineage.get(name, {}),
        )
        conformal = None
        if len(calibration) >= 9:
            conformal = SplitConformalRegressor(
                estimator=model, prefit=True, confidence_level=0.9
            ).conformalize(X[calibration], y[calibration])
            _, interval = conformal.predict_interval(X[te])
            bounds = interval[:, :, 0]
            evaluation[name].update(
                interval=interval.tolist(),
                coverage=float(np.mean((y[te] >= bounds[:, 0]) & (y[te] <= bounds[:, 1]))),
                mean_width=float(np.mean(bounds[:, 1] - bounds[:, 0])),
                calibration_scope=(
                    "independent groups at 1000 K; other temperatures diagnostic only"
                ),
            )
        modelpath = out / (name + ".joblib")
        joblib.dump(dict(predictor=model, conformal=conformal), modelpath)
        restored = joblib.load(modelpath)["predictor"]
        assert np.allclose(prediction, restored.predict(X[te]), atol=1e-6, rtol=1e-5)
        manifest = dict(
            schema_version="material-design-worker-model/1.0",
            method_id=name,
            status="worker_completed_not_collected",
            model_ref=file_ref(modelpath, root),
            environment_sha256=request["environment_ref"]["sha256"],
            dataset_sha256=request["dataset_ref"]["sha256"],
            task_sha256=request["task_ref"]["sha256"],
            training_domain=task["objective"]["target_domain"],
            parameters=json.loads(json.dumps(model.model.get_params(deep=False), default=repr)),
            backend_versions={
                x: importlib.metadata.version(x)
                for x in ("numpy", "scikit-learn", "mapie", "joblib")
            },
            lineage=lineage.get(name, {}),
            transforms=dict(
                mean=model.x_scaler.mean_.tolist(), scale=model.x_scaler.scale_.tolist()
            ),
            split_ref=snapshot["split_ref"],
        )
        write_json(out / (name + ".json"), manifest)
        manifests.append(manifest)
    return write_json(
        out / "evaluation.json",
        dict(
            schema_version="material-design-worker-evaluation/1.0",
            models=manifests,
            evaluation=evaluation,
            test_targets=y[te].tolist(),
            reference_recipe=(
                "predeclared transfer adjustment (0.0001, 50); selected before final test"
                if recipes.get("mlp_transfer", {}).get("adaptation_epochs") == 50
                else "original fixed parameters; no test-based adjustment"
            ),
            strong_signal_accepted=False,
        ),
    )


def predict_bundle(model_manifest, X, *, environment, project_root):
    if model_manifest.get("status") != "collected":
        raise ValueError("model has no completed collection")
    if model_manifest["environment_sha256"] != environment["sha256"]:
        raise ValueError("model environment mismatch")
    ref = model_manifest["model_ref"]
    read_ref(ref, project_root, binary=True)
    bundle = joblib.load(resolve(ref["relative_path"], project_root))
    model = bundle["predictor"]
    X = np.asarray(X, float)
    mean = model.predict(X)
    result = dict(
        mean=mean.tolist(),
        std=None,
        interval=None,
        uncertainty_kind="none",
        domain=model_manifest["training_domain"],
    )
    if bundle["conformal"] is not None:
        _, interval = bundle["conformal"].predict_interval(X)
        result.update(
            interval=interval[:, :, 0].tolist(),
            uncertainty_kind="conformal_interval",
            calibration_scope="1000 K independent-group calibration; other temperatures diagnostic",
        )
    if isinstance(model.model, GaussianProcessRegressor) and model.source is None:
        _, std = model.model.predict(model.x_scaler.transform(X), return_std=True)
        result["std"] = std.tolist()
        if result["interval"] is None:
            result["uncertainty_kind"] = "gp_std"
    if not np.isfinite(mean).all():
        raise ValueError("nonfinite prediction")
    return result


def predict_request(request, *, input_root, output_root):
    if not request.get("features_ref"):
        raise ValueError("features_ref required")
    X = read_ref(request["features_ref"], input_root)
    results = []
    for ref in request["model_refs"]:
        manifest = read_ref(ref, input_root)
        results.append(
            predict_bundle(
                manifest,
                X,
                environment={"sha256": request["environment_ref"]["sha256"]},
                project_root=input_root,
            )
        )
    return write_json(Path(output_root) / "predictions.json", results)
