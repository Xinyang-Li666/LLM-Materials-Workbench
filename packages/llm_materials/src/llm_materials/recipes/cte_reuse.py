"""Endpoint CTE from one equilibrated temperature series, using cbrt(mean V)."""

from math import cbrt, isfinite, log


def _positive(value):
    if type(value) not in (int, float) or not 0 < value <= 1.7976931348623157e308:
        raise ValueError("温度、平均体积及晶格长度必须是有限正数")
    return float(value)


def run(payload: dict) -> dict:
    """Reuse the historical secant convention with actual temperature spacings."""
    rows = payload.get("points")
    if set(payload) != {"points"} or not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("请输入同一体系至少两个温度点 points")
    fields = {"T_K", "mean_V_A3"}
    axes = {"mean_a_A", "mean_b_A", "mean_c_A"}
    if not isinstance(rows[0], dict) or set(rows[0]) not in (fields, fields | axes):
        raise ValueError("每点需 T_K、mean_V_A3，可选完整三轴平均长度 mean_a_A、mean_b_A、mean_c_A")
    if any(not isinstance(row, dict) or row.keys() != rows[0].keys() for row in rows):
        raise ValueError("各温度点的字段必须相同")
    temps = [_positive(row["T_K"]) for row in rows]
    if any(b <= a for a, b in zip(temps, temps[1:])):
        raise ValueError("温度必须严格递增，请先核对扫描方向和重复点")
    volumes = [_positive(row["mean_V_A3"]) for row in rows]
    lengths = [cbrt(v) for v in volumes]
    factor = 1e6 / (temps[-1] - temps[0])
    intervals = [(lengths[i] - lengths[i-1]) / lengths[i-1] * 1e6 /
                 (temps[i] - temps[i-1]) for i in range(1, len(rows))]
    values = {
        "alpha_linear_secant_per_MK": (lengths[-1] / lengths[0] - 1) * factor,
        "alpha_linear_logmean_per_MK": log(lengths[-1] / lengths[0]) * factor,
        "beta_volume_secant_per_MK": (volumes[-1] / volumes[0] - 1) * factor,
    }
    if axes <= rows[0].keys():
        for axis in "abc":
            series = [_positive(row[f"mean_{axis}_A"]) for row in rows]
            values[f"alpha_{axis}_secant_per_MK"] = (series[-1] / series[0] - 1) * factor
    if not all(map(isfinite, [*values.values(), *intervals])):
        raise ValueError("膨胀系数数值超出范围")
    return dict(values, T_K=temps, effective_L_A=lengths, alpha_intervals_per_MK=intervals,
                unit="10^-6 K^-1", basis="cbrt(mean_V_A3)",
                note="等效线膨胀取平均体积的立方根。首尾割线不验证平衡性、相变或统计收敛。")
