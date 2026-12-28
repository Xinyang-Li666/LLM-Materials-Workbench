"""Offline checks for coexistence. No dynamics, curve fitting or phase inference."""
import math

import numpy as np


def _number(value, positive=True):
    if (type(value) not in (float, int) or not math.isfinite(value)
            or (positive and value <= 0)):
        raise ValueError("温度、体积须为正数，压力须为有限数")
    return float(value)


def _rows(rows):
    if (not isinstance(rows, list) or not rows
            or not all(isinstance(row, list) and len(row) == 2 for row in rows)):
        raise ValueError("需要 [温度 K, 每原子体积 Å³] 数对列表")
    return [(_number(t), _number(v)) for t, v in rows]


def _reference(rows, index):
    # Historical read_melting_point used rescaled axes. Linear scaling cancels in r.
    points = sorted(_rows(rows))
    if len(points) != 4 or len({t for t, _ in points}) != 4:
        raise ValueError("固、液参考各需四个不同温度")
    t, v = zip(*points)
    slope = float(np.polyfit(t, v, 1)[0])
    return points[index], slope, (t[0], t[-1])


def run(payload: dict) -> dict:
    if not isinstance(payload, dict) or type(payload.get("phases")) is not int:
        raise ValueError("phases 须为整数 2 或 3")
    phases = payload["phases"]
    if phases == 3:
        fields = ("solid_a", "solid_b", "liquid", "overall_composition", "phase_criterion")
        if set(payload) != {"phases", "pressure_bar", "temperatures_K", *fields}:
            raise ValueError("三相方案字段不符")
        if any(not isinstance(payload[k], str) or not payload[k].strip() for k in fields):
            raise ValueError("请填写相标识、总组成和相平衡判据")
        if payload["solid_a"].strip().casefold() == payload["solid_b"].strip().casefold():
            raise ValueError("两个固相须有不同标识")
        temps = payload["temperatures_K"]
        if not isinstance(temps, list) or not temps:
            raise ValueError("需要计划温度列表")
        return dict(phases=3, mode="plan_check_only", pressure_bar=_number(payload["pressure_bar"], False),
                    temperatures_K=[_number(t) for t in temps], **{k:payload[k] for k in fields},
                    limitation="只核查方案字段。未验证相组成、热力学平衡或实际计算，不能给出共晶温度。")
    if phases != 2 or set(payload) != {"phases", "solid", "liquid", "samples"}:
        raise ValueError("两相需要 solid、liquid、samples 三组温度与每原子体积")
    (ts, vs), ds, sr = _reference(payload["solid"], 1)
    (tl, vl), dl, lr = _reference(payload["liquid"], -1)
    results = []
    for t, v in _rows(payload["samples"]):
        solid, liquid = vs + ds * (t - ts), vl + dl * (t - tl)
        if (not all(math.isfinite(x) and x > 0 for x in (solid, liquid))
                or math.isclose(solid, liquid, rel_tol=1e-12)):
            raise ValueError("外推参考体积无效或无法数值区分")
        raw = (v - solid) / (liquid - solid)
        if not math.isfinite(raw):
            raise ValueError("体积指标非有限值")
        results.append(dict(temperature_K=t, volume_A3_per_atom=v, solid_A3_per_atom=solid,
                            liquid_A3_per_atom=liquid, r_raw=raw, r=min(1.0, max(0.0, raw)),
                            solid_extrapolated=not sr[0] <= t <= sr[1],
                            liquid_extrapolated=not lr[0] <= t <= lr[1]))
    return dict(phases=2, mode="volume_indicator", samples=results,
                limitation="体积指标仅反映与参考态的相对位置，不能直接解释为液相比例或平衡熔点。")
