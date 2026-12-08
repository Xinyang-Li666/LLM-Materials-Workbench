"""Headless XRD engineering entry point. GSAS-II is an optional runtime dependency."""
import argparse
from contextlib import redirect_stdout
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def csv_rows(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def file_ref(path):
    return {"path": str(path.resolve()), "sha256": sha256(path.read_bytes()).hexdigest()}


def finite(value):
    return float(value) if value is not None and np.isfinite(value) else None


def mass_balance(fractions, stoichiometry):
    """Use the modeled crystalline mass basis; report named elemental fractions."""
    masses = {"Hf": 178.49, "Zr": 91.224, "C": 12.011, "N": 14.007, "O": 15.999}
    if set(fractions) != set(stoichiometry) or not np.isclose(sum(fractions.values()), 1):
        raise ValueError("晶相质量分数与化学计量不一致")
    atoms = {}
    for name, fraction in fractions.items():
        species = stoichiometry[name]
        if not species or any(n <= 0 or not np.isfinite(n) for n in species.values()) or fraction < 0:
            raise ValueError("质量分数和化学计量必须物理可行")
        molar_mass = sum(masses[e] * n for e, n in species.items())
        for element, count in species.items():
            atoms[element] = atoms.get(element, 0.0) + fraction * count / molar_mass
    return {"basis": "modeled_crystalline_phases",
            "element_wt_percent": {e: 100 * n * masses[e] for e, n in atoms.items()},
            "element_at_percent": {e: 100 * n / sum(atoms.values()) for e, n in atoms.items()}}


def _values(histogram):
    keys = ("X", "Yobs", "Yweight", "Ycalc", "Background", "Residual")
    return [np.ma.asarray(histogram.getdata(k)) for k in keys]


def _match(before, after):
    return len(before) == len(after) and all(
        np.array_equal(np.ma.getmaskarray(a), np.ma.getmaskarray(b))
        and np.allclose(np.ma.getdata(a), np.ma.getdata(b), equal_nan=True, rtol=0, atol=0)
        for a, b in zip(before, after, strict=True)
    )


def _plot(out, arrays, reflections):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(9, 5))
    upper, lower = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    x, obs, _, calc, _, residual = arrays
    upper.plot(x, obs, label="Observed", lw=0.8)
    upper.plot(x, calc, label="Calculated", lw=0.8)
    upper.set_ylabel("Intensity")
    for i, (name, records) in enumerate(reflections.items()):
        if records:
            upper.plot([p["two_theta_deg"] for p in records], [0.04 + i * 0.04] * len(records),
                       "|", transform=upper.get_xaxis_transform(), label=name)
    upper.legend(fontsize="small")
    lower.axhline(0, color="0.5", lw=0.6)
    lower.plot(x, residual, lw=0.7)
    lower.set(xlabel="2θ (°)", ylabel="Obs − calc")
    fig.tight_layout()
    fig.savefig(out / "refinement.png", dpi=170)


def _reflections(histogram):
    output = {}
    for phase, entry in histogram.reflections().items():
        # GSAS-II standard non-modulated CW powder RefList: h,k,l,multiplicity,d,position,...
        output[phase] = [
            {"hkl": [int(v) for v in row[:3]], "d_angstrom": float(row[4]),
             "two_theta_deg": float(row[5])}
            for row in entry["RefList"] if np.all(np.isfinite(row[:6]))
        ]
    return output


def _refine(g2, data, instrument, phases, out, limits, scan, sigma, expected_wavelengths, profile_terms, background_count, tolerance):
    gpx = out / "final.gpx"
    project = g2.G2Project(newgpx=str(gpx))
    histogram = project.add_powder_histogram(str(data), str(instrument))
    if not str(histogram.InstrumentParameters["Type"][1]).startswith("PXC"):
        raise ValueError("首版精修仅支持恒波长粉末 XRD")
    if expected_wavelengths:
        configured = [histogram.InstrumentParameters[k][1] for k in ("Lam", "Lam1", "Lam2")
                      if k in histogram.InstrumentParameters]
        if len(configured) != len(expected_wavelengths) or not np.allclose(configured, expected_wavelengths, atol=5e-5, rtol=0):
            raise ValueError("仪器文件与扫描声明使用的波长不一致")
    # The upstream XYE reader clips nonpositive intensities. Restore the
    # original observation and explicit weights before performing any fit.
    observed = histogram.data["data"][1]
    if len(observed[0]) != len(scan.angle) or not np.allclose(observed[0], scan.angle, atol=1e-9, rtol=0):
        raise ValueError("GSAS-II 导入角度或行数与扫描不一致")
    observed[0] = scan.angle.copy()
    observed[1] = scan.intensity.copy()
    observed[2] = 1 / sigma ** 2
    models = [project.add_phase(str(path), phasename=name, histograms=[histogram])
              for name, path in phases.items()]
    histogram.set_refinements({"Background": {"type": "chebyschev-1", "no. coeffs": background_count, "refine": True}})
    if limits is not None:
        histogram.set_refinements({"Limits": limits})
    histogram.SampleParameters["Scale"][1] = False
    for phase in models:
        phase.set_HAP_refinements({"Scale": True})
    project.set_Controls("cycles", 18)
    project.data["Controls"]["data"]["min dM/M"] = tolerance
    project.refine()
    models[0].set_refinements({"Cell": True})
    project.refine()
    # Fit only the selected positive-width profile terms after stabilizing
    # the scales and crystal cell. Keep zero and sample displacement fixed.
    if profile_terms:
        histogram.set_refinements({"Instrument Parameters": profile_terms})
    project.refine()
    # GSAS-II also stops on small change in chi-square. Run the stabilized
    # configuration once more before applying the separate shift/esd gate.
    project.refine()
    before = _values(project.histograms()[0])
    project.save()
    reopened = g2.G2Project(gpxfile=str(gpx))
    hist = reopened.histograms()[0]
    arrays = _values(hist)
    if not _match(before, arrays) or [p.name for p in reopened.phases()] != list(phases):
        raise ValueError("GPX 重开后谱数据或相名称不一致")
    reflections = _reflections(hist)
    used = ~np.ma.getmaskarray(arrays[0]) & ~np.ma.getmaskarray(arrays[3])
    x, obs, weights, fit, _, _ = map(np.ma.getdata, arrays)
    used &= weights > 0
    if not np.any(used):
        raise ValueError("精修无可用数据点")
    rwp = hist.get_wR()
    denom = np.dot(weights[used], obs[used] ** 2)
    measured_rwp = finite(100 * np.sqrt(np.dot(weights[used], (obs[used] - fit[used]) ** 2) / denom)) if denom > 0 else None
    covariance = reopened.data["Covariance"]["data"]
    shifts, sigmas = reopened.get_LastFitResults()
    shift_ratios = [] if not shifts or not sigmas else [
        abs(v) / sigmas[k] for k, v in shifts.items() if sigmas.get(k, 0) > 0
    ]
    matrix = np.asarray(covariance.get("covMatrix"))
    names = covariance.get("varyList", [])
    covariance_ok = matrix.shape == (len(names), len(names)) and bool(np.all(np.isfinite(matrix)))
    scales = {p.name: finite(p.data["Histograms"][hist.name]["Scale"][0]) for p in reopened.phases()}
    cell = {p.name: {k: finite(v) for k, v in p.get_cell().items()} for p in reopened.phases()}
    physical = all(v is not None and v >= 0 for v in scales.values()) and all(
        all(values.get(k) is not None and values[k] > 0 for k in ("length_a", "length_b", "length_c", "volume"))
        for values in cell.values()
    )
    max_shift = finite(max(shift_ratios, default=np.nan))
    termination = covariance.get("Rvals", {})
    engine_converged = bool(termination.get("converged")) and not (termination.get("Aborted") or termination.get("SVD0"))
    stable = bool(engine_converged and physical and covariance_ok and max_shift is not None and max_shift < 0.10
                  and measured_rwp is not None and rwp is not None and abs(rwp - measured_rwp) < 0.02)
    raw_fractions = hist.ComputeMassFracs() if stable else {}
    fractions = {k: finite(v[0]) for k, v in raw_fractions.items()}
    if fractions and (any(v is None or v < 0 for v in fractions.values()) or not np.isclose(sum(fractions.values()), 1)):
        stable, fractions = False, {}
    csv_rows(out / "profile.csv",
             ("two_theta_deg", "I_obs", "weight", "I_calc", "I_background", "I_diff", "used"),
             zip(*(np.ma.getdata(v) for v in arrays), used, strict=True))
    write_json(out / "reflections.json", reflections)
    _plot(out, arrays, reflections)
    summary = {"numeric_status": "converged" if stable else "needs_review", "reopened": True,
               "rwp_percent": finite(rwp), "recomputed_rwp_percent": measured_rwp,
               "max_shift_over_esd": max_shift, "covariance_finite": covariance_ok,
               "engine_converged": engine_converged, "engine_note": str(termination.get("msg") or ""),
               "cell": cell, "scales": scales, "free_parameters": list(names),
               "conditional_crystalline_mass_fraction": fractions or None,
               "points": int(len(x)), "used_points": int(used.sum()),
               "instrument_parameters": {k: str(v[1]) for k, v in hist.InstrumentParameters.items()}}
    write_json(out / "result.json", summary)
    return summary


def diagnostic_kbeta(peaks, primary, kbeta):
    """Predict Cu Kβ companion positions from accepted main-phase peaks."""
    if not (0 < kbeta < primary):
        raise ValueError("Kβ 波长应小于 Kα₁ 波长")
    return [
        {"hkl": p["hkl"], "two_theta_deg": float(np.degrees(2 * np.arcsin(
            (kbeta / primary) * np.sin(np.radians(p["center_deg"] / 2)))))}
        for p in peaks if p["accepted"] and p["center_deg"] is not None
    ]


def run(request, out):
    from .xrd_peaks import read_scan, fit_b1
    out.mkdir(parents=True, exist_ok=False)
    scan = read_scan(Path(request["scan"]), **request.get("scan_options", {}))
    write_json(out / "request.json", {"request": request, "scan": file_ref(Path(request["scan"])),
                                     "metadata": scan.metadata})
    if request.get("mode") != "refine" or request.get("fit_b1", True):
        results = fit_b1(scan, **request.get("peak_options", {}))
        if request.get("kbeta_wavelength") is not None:
            results["kbeta_diagnostic"] = {
                "status": "positions_only",
                "companions": diagnostic_kbeta(
                    results["peaks"], results["diagnostics"]["wavelength_angstrom"],
                    request["kbeta_wavelength"],
                ),
            }
        write_json(out / "peaks.json", results)
        from matplotlib.figure import Figure
        fig = Figure(figsize=(9, 4))
        ax = fig.subplots()
        ax.plot(scan.angle, scan.intensity, linewidth=0.7)
        for point in results["peaks"]:
            if point["accepted"]:
                ax.axvline(point["center_deg"], color="C1", linewidth=0.65, alpha=0.8)
        ax.set(xlabel="2θ (°)", ylabel="Intensity")
        fig.tight_layout()
        fig.savefig(out / "peaks.png", dpi=160)
        keys = ("hkl", "center_deg", "fwhm_deg", "area", "accepted")
        csv_rows(out / "peak_positions.csv", keys, ([p.get(k) for k in keys] for p in results["peaks"]))
    if request.get("mode") != "refine":
        return {"status": "completed", "output": str(out.resolve())}
    return refine_scan(scan, request, out)


def refine_scan(scan, request, out):
    from GSASII import GSASIIscriptable as g2
    instrument = Path(request["instrument"]).resolve(strict=True)
    sigma = np.ones_like(scan.angle) if scan.sigma is None else scan.sigma
    data = out.resolve() / "observed.xye"
    np.savetxt(data, np.column_stack((scan.angle, scan.intensity, sigma)), fmt="%.12g")
    # GSAS-II's XYE reader may replace weights on nonpositive points.
    # Compare re-opened input against this request before reporting use.
    if request.get("peak_options", {}).get("wavelength2") is not None:
        expected = [request["peak_options"].get("wavelength", 1.540593), request["peak_options"]["wavelength2"]]
    elif "wavelength" in request.get("peak_options", {}):
        expected = [request["peak_options"]["wavelength"]]
    else:
        expected = request.get("expected_wavelengths")
    params = g2.GSASIIpath.GetVersionNumber()
    profile_terms = request.get("profile_terms", ["W"])
    if not isinstance(profile_terms, list) or any(x not in {"W", "X", "Y"} for x in profile_terms):
        raise ValueError("profile_terms 仅支持 W、X、Y")
    background_count = request.get("background_count", 6)
    tolerance = request.get("fit_tolerance", 1e-6)
    if type(background_count) is not int or not 1 <= background_count <= 12 or not 1e-8 <= tolerance <= 1e-3:
        raise ValueError("背景系数数量或最小损失变化容差越界")
    models = request["models"]
    if not models:
        raise ValueError("至少指定一套晶相模型")
    checks = {}
    manifests = {}
    for name, model in models.items():
        if not name.isascii() or not name.replace("-", "").isalnum() or not model:
            raise ValueError("无效的候选模型名称")
        branch = out / name
        branch.mkdir()
        phases = {p: Path(f).resolve(strict=True) for p, f in model.items()}
        manifests[name] = {p: file_ref(f) for p, f in phases.items()}
        try:
            result = _refine(g2, data, instrument, phases, branch, request.get("limits"), scan, sigma, expected, profile_terms, background_count, tolerance)
            profile = np.genfromtxt(branch / "profile.csv", delimiter=",", skip_header=1, usecols=(0, 1, 2))
            audit = np.allclose(profile, np.column_stack((scan.angle, scan.intensity, 1 / sigma ** 2)))
            if not audit:
                result.update(numeric_status="input_mismatch", conditional_crystalline_mass_fraction=None)
            result["source_input_reproduced"] = bool(audit)
            write_json(branch / "result.json", result)
        except (RuntimeError, ValueError, KeyError, ArithmeticError, np.linalg.LinAlgError,
                g2.G2ScriptException) as error:
            result = {"numeric_status": "failed", "reason": str(error)}
            write_json(branch / "result.json", result)
        checks[name] = result
    usable = sum(r["numeric_status"] == "converged" for r in checks.values())
    verdict = {"status": "evaluated" if usable == len(checks) else "partial" if usable else "failed",
               "engine": str(params), "instrument": file_ref(instrument), "structures": manifests,
               "phase_evidence": "undetermined_competing_models" if len(checks) > 1 else "single_model_tested",
               "selected_phase_fraction": None, "models": checks}
    if request.get("stoichiometry"):
        for model_name, value in checks.items():
            fractions = value.get("conditional_crystalline_mass_fraction")
            declared = request["stoichiometry"]
            if fractions and fractions.keys() <= declared.keys():
                value["conditional_element_balance"] = mass_balance(
                    fractions, {key: declared[key] for key in fractions}
                )
                write_json(out / model_name / "result.json", value)
    write_json(out / "audit.json", verdict)
    csv_rows(out / "model_comparison.csv",
             ("model", "numeric_status", "Rwp_percent", "max_shift_over_esd"),
             ((k, v["numeric_status"], v.get("rwp_percent"), v.get("max_shift_over_esd")) for k, v in checks.items()))
    return {"status": verdict["status"], "output": str(out.resolve())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError("请选一个新的输出目录，已存在的结果可以直接回读")
        request = json.loads(args.request.read_text(encoding="utf-8-sig"))
        if request.get("mode") not in {"peaks", "refine"}:
            raise ValueError("mode 应为 peaks 或 refine")
        with redirect_stdout(sys.stderr):
            result = run(request, args.output)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["status"] in {"completed", "evaluated"} else 2
    except (ValueError, ImportError, OSError, KeyError) as exc:
        result = {"status": "failed", "reason": str(exc), "output": str(args.output.resolve())}

        print(json.dumps(result, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

