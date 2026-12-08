"""水相质量作用与组分守恒。pH 总是按氢离子活度定义。"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from llm_matgen.aqueous import has_source_text


def number(value, label):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{label} 必须是有限数")
    return value


def calculate(request):
    components = request["components"]
    species = request["species"]
    constants = request["constants"]
    names = list(components)
    keys = list(constants)
    labels = names + [item["name"] for item in species]
    if not names or len(set(labels)) != len(labels):
        raise ValueError("组分不能为空，物种名称须唯一")
    totals = np.array([number(components[n]["total_M"], n) for n in names])
    if np.any(totals <= 0):
        raise ValueError("组分总浓度须为正；缺席的组分应从配方中移除")
    temperature = number(request["temperature_K"], "temperature_K")
    model = request["activity_model"]
    if temperature <= 0 or model not in ("davies", "ideal"):
        raise ValueError("温度须为正，支持 davies 或 ideal")
    davies = model == "davies"
    A = number(request["davies_A"], "davies_A") if davies else 0.
    if davies and A <= 0:
        raise ValueError("请提供与温度对应的正 Davies A")
    for k, entry in constants.items():
        if entry["status"] not in ("verified", "pending") or not has_source_text(entry.get("source")):
            raise ValueError(f"{k} 的核对状态或出处无效，出处须为 DOI、HTTP(S) 网址或含作者/机构、年份、标题及表页/条目的书目")
        if abs(number(entry["temperature_K"], k) - temperature) > 1e-6:
            raise ValueError(f"{k} 与计算温度不一致")
        if davies and number(entry["ionic_strength_M"], k) != 0:
            raise ValueError(f"{k} 不是无限稀释常数，不能重复作 Davies 修正")
    logk = np.array([number(constants[k]["logK"], k) for k in keys])
    z0 = np.array([number(components[n]["charge"], n) for n in names])
    matrix = np.zeros((len(labels), len(names)))
    matrix[:len(names)] = np.eye(len(names))
    factors = np.zeros((len(labels), len(keys)))
    hydrogen = np.zeros(len(labels))
    charges = np.zeros(len(labels))
    charges[:len(names)] = z0
    for i, item in enumerate(species, len(names)):
        for name, coeff in item["stoich"].items():
            matrix[i, names.index(name)] = number(coeff, name)
        hydrogen[i] = number(item.get("H", 0), "H")
        charges[i] = number(item["charge"], "charge")
        for key, coeff in item["logK_terms"].items():
            factors[i, keys.index(key)] = number(coeff, key)
    if np.any(matrix < 0) or not np.allclose(matrix @ z0 + hydrogen, charges, rtol=0, atol=1e-10):
        raise ValueError("物种组成或电荷与形成反应不符")
    bg = request.get("background", [])
    bg_i = bg_q = 0.
    for ion in bg:
        c, z = number(ion["M"], "背景浓度"), number(ion["charge"], "背景电荷")
        if c < 0:
            raise ValueError("背景浓度不能为负")
        bg_i += 0.5 * c * z*z
        bg_q += c * z
    titration = request.get("balance_with_monovalent_titrant", False)
    if not isinstance(titration, bool):
        raise ValueError("balance_with_monovalent_titrant 需要布尔值")
    phs = request["pH"]
    if isinstance(phs, dict):
        start, stop, step = (number(phs[k], k) for k in ("start", "stop", "step"))
        if step <= 0 or stop < start:
            raise ValueError("pH 扫描需要正步长，终点须大于或等于起点")
        intervals = (stop - start) / step
        if not np.isclose(intervals, round(intervals), rtol=0, atol=1e-9):
            raise ValueError("pH 扫描的终点应落在网格上")
        phs = np.linspace(start, stop, round(intervals) + 1).tolist()
    if not isinstance(phs, list):
        phs = [phs]
    if not phs:
        raise ValueError("pH 列表为空")

    def solve(ph, values, guess):
        beta = factors @ values

        def state(x):
            ionic = 10**x[-1]
            sqrt_i = np.sqrt(ionic)
            g = -A * (sqrt_i/(1+sqrt_i) - 0.3*ionic)
            # 未知量为游离组分的浓度对数，pH 项直接给出氢离子活度。
            lgc = matrix @ (x[:-1] + g*z0**2) + beta - ph*hydrogen - g*charges**2
            c = 10**np.clip(lgc, -300, 90)
            h = 10**np.clip(-ph-g, -300, 90)
            charge = float(c @ charges + h + bg_q)
            computed_i = 0.5*(c @ (charges**2) + h) + bg_i
            if titration:
                computed_i += abs(charge)/2
            return c, charge, computed_i

        def residual(x):
            c, _, ionic = state(x)
            return np.r_[np.log10((c @ matrix)/totals), np.log10(ionic)-x[-1]]

        opt = least_squares(residual, guess, bounds=(-300, 2), ftol=1e-13, xtol=1e-13, gtol=1e-13)
        if not opt.success or np.max(np.abs(residual(opt.x))) > 1e-8:
            raise ValueError(f"pH={ph} 时质量守恒或离子强度未收敛")
        c, charge, ionic = state(opt.x)
        fractions = 100 * c[:, None]*matrix / totals
        ranking = {}
        for j, name in enumerate(names):
            rows = [(labels[i], float(fractions[i, j])) for i in range(len(labels)) if matrix[i, j] > 0]
            ranking[name] = dict(sorted(rows, key=lambda x: -x[1]))
        report = dict(pH=ph, concentration_M=dict(zip(labels, c)), fraction_percent=ranking,
                      mass_residual_M=dict(zip(names, c @ matrix - totals)), ionic_strength_M=ionic,
                      charge_before_titrant_M=charge, titrant_charge_equivalent_M=-charge if titration else 0.,
                      qualitative=bool(davies and ionic > 0.5))
        return report, opt.x

    reports = []
    for ph in phs:
        ph = number(ph, "pH")
        initial_i = max(bg_i + 0.5*totals @ (z0**2), 1e-7)
        report, x = solve(ph, logk, np.log10(np.r_[totals, initial_i]))
        base = {n: list(r)[:3] for n,r in report["fraction_percent"].items()}
        scans = []
        for j, key in enumerate(keys):
            for step in (-0.3, 0.3):
                altered = logk.copy()
                altered[j] += step
                other, _ = solve(ph, altered, x)
                rank = {n:list(r)[:3] for n,r in other["fraction_percent"].items()}
                scans.append(dict(constant=key, delta_log10=step, top3=rank,
                                  changed={n: rank[n] != base[n] for n in names},
                                  qualitative=other["qualitative"]))
        report["sensitivity"] = scans
        reports.append(report)
    pending = any(v["status"] == "pending" for v in constants.values())
    sources = {key: {"units": None, "access_date": None, **entry} for key, entry in constants.items()}
    return dict(status="preliminary" if pending or request.get("omissions") else "verified_inputs",
                omissions=request.get("omissions", []), assumptions=request.get("assumptions", []),
                constants=sources, temperature_K=temperature, activity_model=model, points=reports)


def run(args):
    try:
        request = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
        result = calculate(request)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"物种输入字段无效或缺失：{exc}") from exc
    output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        if Path(args.output).exists():
            raise ValueError("输出文件已存在")
        with Path(args.output).open("x", encoding="utf-8") as f:
            f.write(output + "\n")
    else:
        print(output)
    return 0
