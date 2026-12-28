"""Explicit local steps. No scheduler, plugin discovery, or runtime access."""
import json
import math
from hashlib import sha256
from importlib.resources import files
from pathlib import Path

STEPS = {
    "linear-thermal-expansion": ("cte_reuse", ("cte",)),
    "deepmd-active-learning": ("deepmd_reuse", ("deepmd",)),
    "phase-coexistence": ("coexistence_reuse", ("two-phase", "three-phase")),
}


def example(name):
    if not any(name in names for _, names in STEPS.values()):
        raise ValueError("未知示例，请查询方法详情")
    return json.loads(files(__package__).joinpath("examples", name + ".json").read_bytes())


def _unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError("输入有重复字段")
        data[key] = value
    return data


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("输入数值必须有限")
    return number


def evaluate(method_id, path):
    if method_id not in STEPS:
        raise ValueError("该方法没有离线步骤，请用 --show 核对入口")
    path = Path(path)
    if not path.is_file():
        raise ValueError("请提供本地 JSON 文件")
    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique,
                         parse_float=_finite, parse_constant=_finite)
    if not isinstance(payload, dict):
        raise ValueError("输入必须是 JSON 对象")
    if method_id == "linear-thermal-expansion":
        from .cte_reuse import run
    elif method_id == "deepmd-active-learning":
        from .deepmd_reuse import run
    else:
        from .coexistence_reuse import run
    result = run(payload)
    json.dumps(result, allow_nan=False)
    return dict(method_id=method_id, method_version=1, input_sha256=sha256(raw).hexdigest(),
                result=result, local_only=True, submitted=False)
