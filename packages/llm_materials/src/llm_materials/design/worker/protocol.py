"""Small frozen JSON/file protocol shared by learning and generation."""

import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath


def learning_recipe(method_id, seed, parameters):
    """Resolve only the original recipe or the predeclared transfer adjustment."""
    supported = {
        "dummy_mean",
        "gp",
        "hist_gradient_boosting",
        "mlp_scratch",
        "mlp_transfer",
        "delta_gp",
    }
    if method_id not in supported or type(seed) is not int or not isinstance(parameters, dict):
        raise ValueError("invalid frozen learning recipe")
    recipe = dict(
        hidden_layer_sizes=[32, 16],
        activation="tanh",
        solver="adam",
        alpha=1e-8 if method_id in ("gp", "delta_gp") else 0.001,
        batch_size=32,
        warm_start=True,
        tol=0,
        n_iter_no_change=1000,
        early_stopping=False,
        random_state=seed,
        source_epochs=200,
        adaptation_epochs=100,
        max_iter=100 if method_id == "hist_gradient_boosting" else 200,
        max_leaf_nodes=7,
        min_samples_leaf=5,
        l2_regularization=1,
        normalize_y=True,
        n_restarts_optimizer=0,
        learning_rate_init=0.0003 if method_id == "mlp_transfer" else 0.001,
    )
    if method_id == "mlp_transfer":
        pair = (
            parameters.get("learning_rate_init", 0.0003),
            parameters.get("adaptation_epochs", 100),
        )
        if pair not in ((0.0003, 100), (0.0001, 50)):
            raise ValueError("unsupported transfer learning-rate/epoch combination")
        recipe.update(learning_rate_init=float(pair[0]), adaptation_epochs=int(pair[1]))
    for key, value in parameters.items():
        expected = recipe.get(key)
        valid_type = type(value) is type(expected)
        if type(expected) is float:
            valid_type = type(value) in (int, float)
        if type(expected) is list:
            valid_type = type(value) is list and all(type(x) is int for x in value)
        if key not in recipe or not valid_type or value != expected:
            raise ValueError("worker supports only frozen declared recipes")
    return recipe


def resolve(path, root):
    p = PurePosixPath(path)
    if (
        p.is_absolute()
        or PureWindowsPath(path).drive
        or "\\" in path
        or any(x in ("", ".", "..") for x in path.split("/"))
    ):
        raise ValueError("unsafe worker path")
    root = Path(root).resolve()
    result = (root / path).resolve()
    if not result.is_relative_to(root):
        raise ValueError("worker path escapes root")
    return result


def read_ref(ref, root, *, binary=False):
    data = resolve(ref["relative_path"], root).read_bytes()
    if len(data) != ref["size_bytes"] or hashlib.sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError("worker input fingerprint mismatch")
    return data if binary else json.loads(data)


def file_ref(path, root):
    path = Path(path)
    data = path.read_bytes()
    return dict(
        relative_path=path.resolve().relative_to(Path(root).resolve()).as_posix(),
        sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
        media_type="application/json" if path.suffix == ".json" else "application/octet-stream",
    )


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")
    return path


def selected_rows(rows, splits):
    """Preserve source order but never convert audit-excluded records to numbers."""
    allowed = {"train", "validation", "calibration", "test", "source_train"}
    assignments = splits["row_ids"]
    if set(assignments) - allowed:
        raise ValueError("unknown split purpose")
    selected = {row_id for ids in assignments.values() for row_id in ids}
    available = {row["row_id"] for row in rows}
    if len(available) != len(rows) or not selected <= available:
        raise ValueError("split row identities missing or duplicated")
    return [row for row in rows if row["row_id"] in selected]
