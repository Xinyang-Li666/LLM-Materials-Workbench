"""Fixed-cell Einstein MSD analysis using the MDAnalysis implementation."""

from __future__ import annotations

import math

import numpy as np

from ..recipes.diffusion import ProductionQualification
from .diffusion_io import (
    DiffusionCapabilityUnavailable,
    DiffusionTrajectory,
    estimate_diffusion_memory_bytes,
)
from .diffusion_models import (
    DiffusionAnalysisParameters,
    DiffusionEstimate,
    DiffusionQualificationSummary,
    DiffusionResult,
    MSDSeries,
    QualificationEvidence,
)
from .statistics import EstimateStatus, moving_block_bootstrap_mean


def analyze_self_diffusion(
    trajectory: DiffusionTrajectory,
    parameters: DiffusionAnalysisParameters,
    qualification: ProductionQualification | None,
) -> DiffusionResult:
    """Estimate species and directional D values without promoting unqualified data."""
    try:
        import MDAnalysis as mda
        from MDAnalysis.analysis.msd import EinsteinMSD
    except ImportError as error:
        raise DiffusionCapabilityUnavailable(
            "CAPABILITY_UNAVAILABLE: install llm-materials[diffusion]"
        ) from error

    n_frames, n_atoms, _ = trajectory.positions_A.shape
    memory_bytes = estimate_diffusion_memory_bytes(n_frames, n_atoms)
    if memory_bytes > parameters.maximum_working_memory_bytes:
        raise MemoryError(
            f"diffusion analysis needs about {memory_bytes} bytes, above the configured limit"
        )
    times = trajectory.times_ps
    diagnostic_frames: int | None = None
    if parameters.window_mode == "pre_registered":
        start_ps = parameters.window_start_ps
        end_ps = parameters.window_end_ps
        start_index = int(np.searchsorted(times, start_ps, side="left"))
        stop_index = int(np.searchsorted(times, end_ps, side="right"))
    else:
        diagnostic_frames = max(2, int(math.ceil(n_frames * parameters.diagnostic_fraction)))
        diagnostic_duration = float(times[diagnostic_frames - 1] - times[0])
        frame_interval = float(np.median(np.diff(times)))
        lag_frames = int(math.ceil(parameters.maximum_lag_ps / frame_interval))
        if diagnostic_duration < parameters.maximum_lag_ps:
            return _inconclusive_result(
                trajectory, memory_bytes, "DIAGNOSTIC_WINDOW_TOO_SHORT", times[0], times[-1]
            )
        start_index = diagnostic_frames + lag_frames
        stop_index = n_frames
        start_ps = float(times[min(start_index, n_frames - 1)])
        end_ps = float(times[-1])
        if start_index >= stop_index or end_ps - start_ps < 4 * parameters.maximum_lag_ps:
            return _inconclusive_result(
                trajectory, memory_bytes, "ESTIMATION_WINDOW_TOO_SHORT", start_ps, end_ps
            )
    if start_index < 0 or stop_index > n_frames or stop_index - start_index < 3:
        return _inconclusive_result(
            trajectory, memory_bytes, "REGISTERED_WINDOW_OUTSIDE_TRAJECTORY", times[0], times[-1]
        )
    start_ps = float(times[start_index])
    end_ps = float(times[stop_index - 1])

    element_types: dict[str, list[int]] = {}
    for type_id, element in trajectory.element_by_type.items():
        element_types.setdefault(element, []).append(type_id)
    if parameters.selection.lower() == "all":
        selected_species = sorted(element_types)
    elif parameters.selection in element_types:
        selected_species = [parameters.selection]
    else:
        raise ValueError("diffusion selection must be 'all' or a mapped element symbol")

    delta_t = float(np.median(np.diff(times)))
    analysis_universe = trajectory.universe
    if parameters.reference_frame != "lab":
        positions = trajectory.positions_A.copy()
        atom_masses = np.asarray(
            [
                trajectory.masses_amu[trajectory.element_by_type[int(type_id)]]
                for type_id in trajectory.lammps_types
            ],
            dtype=float,
        )
        if parameters.reference_frame == "mass_center_of_mass":
            reference_mask = np.ones(n_atoms, dtype=bool)
        else:
            host_types = {
                type_id
                for type_id, element in trajectory.element_by_type.items()
                if element == parameters.host_species
            }
            reference_mask = np.isin(trajectory.lammps_types, tuple(host_types))
            if not np.any(reference_mask):
                raise ValueError("host species is not present in the trajectory")
        reference_masses = atom_masses[reference_mask]
        center = np.einsum("fai,a->fi", positions[:, reference_mask, :], reference_masses) / float(
            np.sum(reference_masses)
        )
        positions -= center[:, None, :]
        analysis_universe = mda.Universe.empty(n_atoms, trajectory=True)
        analysis_universe.add_TopologyAttr(
            "types", [str(int(type_id)) for type_id in trajectory.lammps_types]
        )
        analysis_universe.add_TopologyAttr("masses", atom_masses)
        analysis_universe.load_new(
            positions,
            format="MEMORY",
            dt=delta_t,
        )

    estimates: list[DiffusionEstimate] = []
    diagnostics: dict[str, object] = {
        "window_mode": parameters.window_mode,
        "diagnostic_fraction": parameters.diagnostic_fraction,
        "estimation_window_start_ps": start_ps,
        "estimation_window_end_ps": end_ps,
        "maximum_lag_ps": parameters.maximum_lag_ps,
        "actual_total_duration_ps": float(times[-1] - times[0]),
        "resource_estimate_bytes": memory_bytes,
        "library": "MDAnalysis.analysis.msd.EinsteinMSD",
    }
    fit_diagnostics: dict[str, object] = {}
    msd_series: list[dict[str, object]] = []
    physical_status = (
        "missing"
        if qualification is None
        else "qualified"
        if qualification.qualified
        else "unqualified"
    )
    axes = (("xyz", "xyz"), ("x", "x"), ("y", "y"), ("z", "z"))
    selected_lags: dict[str, float | None] = {}
    for species in selected_species:
        type_clause = " or ".join(f"type {type_id}" for type_id in element_types[species])
        for direction, msd_type in axes:
            selected_tau = parameters.maximum_lag_ps
            if parameters.window_mode == "diagnostic_split":
                diagnostic_msd = EinsteinMSD(
                    trajectory.universe,
                    select=type_clause,
                    msd_type=msd_type,
                    fft=True,
                ).run(start=0, stop=diagnostic_frames, step=1)
                diagnostic_lag = np.asarray(diagnostic_msd.results.delta_t_values, dtype=float)
                diagnostic_values = np.asarray(diagnostic_msd.results.timeseries, dtype=float)
                selected_tau, candidate_count = _select_diagnostic_lag(
                    diagnostic_lag,
                    diagnostic_values,
                    direction,
                    maximum_lag_ps=parameters.maximum_lag_ps,
                    frame_interval_ps=delta_t,
                    diagnostic_frame_count=diagnostic_frames or 0,
                )
                diagnostics.setdefault("diagnostic_window_candidates", {})[
                    f"{species}:{direction}"
                ] = {"accepted_count": candidate_count, "selected_tau_ps": selected_tau}
            selected_lags[f"{species}:{direction}"] = selected_tau
            result = EinsteinMSD(
                analysis_universe,
                select=type_clause,
                msd_type=msd_type,
                fft=True,
            ).run(start=start_index, stop=stop_index, step=1)
            lag = np.asarray(result.results.delta_t_values, dtype=float)
            msd = np.asarray(result.results.timeseries, dtype=float)
            origins = np.arange(len(lag), 0, -1, dtype=int)
            valid = (
                (lag > 0) & (lag <= (selected_tau or parameters.maximum_lag_ps)) & np.isfinite(msd)
            )
            lag, msd, origins = lag[valid], msd[valid], origins[valid]
            msd_series.append(
                MSDSeries(
                    species=species,
                    direction=direction,
                    lag_time_ps=tuple(float(value) for value in lag),
                    msd_A2=tuple(float(value) for value in msd),
                    origin_count=tuple(int(value) for value in origins),
                ).model_dump(mode="json")
            )
            fit = _fit_normal_diffusion(lag, msd, direction)
            d_native = fit["diffusion"]
            fit_origins = origins[
                (lag >= float(fit["fit_start_ps"])) & (lag <= float(fit["fit_end_ps"]))
            ]
            origin_count = int(np.min(fit_origins)) if len(fit_origins) else 0
            normal = selected_tau is not None and bool(fit["normal"]) and origin_count >= 100
            fit_diagnostics[f"{species}:{direction}"] = {
                "r_squared": fit["r_squared"],
                "log_log_slope": fit["log_log_slope"],
                "sensitivity": fit["sensitivity"],
                "fit_start_ps": fit["fit_start_ps"],
                "fit_end_ps": fit["fit_end_ps"],
            }
            estimates.append(
                DiffusionEstimate(
                    species=species,
                    direction=direction,
                    diffusion_A2_per_ps=d_native if normal else None,
                    diffusion_m2_per_s=d_native * 1.0e-8 if normal else None,
                    estimate_kind="full_segment",
                    window_start_ps=start_ps,
                    window_end_ps=end_ps,
                    origin_count=origin_count,
                    block_count=0,
                    standard_error_A2_per_ps=None,
                    confidence_interval_A2_per_ps=None,
                    confidence_target=None,
                    confidence_level=None,
                    calibration_status="insufficient",
                    physical_status=physical_status,
                    fit_status="normal_diffusion" if normal else "unresolved",
                    statistical_status="insufficient",
                    failure_codes=()
                    if normal and physical_status == "qualified"
                    else ("PHYSICAL_QUALIFICATION_MISSING",)
                    if normal and physical_status == "missing"
                    else ("DIFFUSION_NOT_RESOLVED",)
                    if not normal
                    else ("PRODUCTION_UNQUALIFIED",),
                )
            )
            block_frames = int(parameters.block_length_ps / delta_t)
            block_count = (stop_index - start_index) // block_frames if block_frames else 0
            if (
                normal
                and selected_tau is not None
                and block_frames * delta_t >= 4 * selected_tau
                and block_count >= parameters.minimum_blocks
                and frame_lag_limit_for_block(selected_tau, delta_t, block_frames)
            ):
                block_values = _block_diffusion_values(
                    EinsteinMSD,
                    analysis_universe,
                    type_clause,
                    msd_type,
                    start_index,
                    block_frames,
                    block_count,
                    selected_tau,
                    direction,
                )
                two_block_frames = 2 * block_frames
                two_block_count = (stop_index - start_index) // two_block_frames
                two_block_values = (
                    _block_diffusion_values(
                        EinsteinMSD,
                        analysis_universe,
                        type_clause,
                        msd_type,
                        start_index,
                        two_block_frames,
                        two_block_count,
                        selected_tau,
                        direction,
                    )
                    if two_block_count >= 4
                    else None
                )
                if block_values is not None:
                    block_mean = float(np.mean(block_values))
                    disagreement = abs(block_mean - d_native) / max(abs(d_native), 1e-15)
                    block_standard_error = (
                        float(np.std(block_values, ddof=1) / math.sqrt(len(block_values)))
                        if len(block_values) > 1
                        else 0.0
                    )
                    two_block_standard_error = (
                        float(np.std(two_block_values, ddof=1) / math.sqrt(len(two_block_values)))
                        if two_block_values is not None and len(two_block_values) > 1
                        else None
                    )
                    if two_block_standard_error is None:
                        stability_change = None
                        stability_passed = False
                    elif block_standard_error == 0:
                        stability_change = 0.0 if two_block_standard_error == 0 else math.inf
                        stability_passed = two_block_standard_error == 0
                    else:
                        stability_change = (
                            abs(two_block_standard_error - block_standard_error)
                            / block_standard_error
                        )
                        stability_passed = stability_change <= 0.25
                    fit_diagnostics[f"{species}:{direction}"]["block_stability"] = {
                        "B_standard_error": block_standard_error,
                        "2B_standard_error": two_block_standard_error,
                        "relative_change": stability_change,
                        "passed": stability_passed,
                    }
                    bootstrap = (
                        moving_block_bootstrap_mean(
                            tuple(block_values),
                            block_length=1,
                            resamples=parameters.bootstrap_samples,
                            seed=parameters.bootstrap_seed,
                            confidence_level=0.95,
                            min_blocks=parameters.minimum_blocks,
                        )
                        if disagreement <= 0.2 and stability_passed
                        else None
                    )
                    interval = (
                        bootstrap.confidence_interval
                        if bootstrap is not None and bootstrap.status is EstimateStatus.PASSED
                        else None
                    )
                    estimates.append(
                        DiffusionEstimate(
                            species=species,
                            direction=direction,
                            diffusion_A2_per_ps=block_mean,
                            diffusion_m2_per_s=block_mean * 1e-8,
                            estimate_kind="block_mean",
                            window_start_ps=start_ps,
                            window_end_ps=end_ps,
                            origin_count=origin_count,
                            block_count=block_count,
                            standard_error_A2_per_ps=block_standard_error,
                            confidence_interval_A2_per_ps=(
                                (interval.lower, interval.upper) if interval is not None else None
                            ),
                            confidence_target=(
                                "arithmetic mean of equal-length block diffusion estimates"
                                if interval is not None
                                else None
                            ),
                            confidence_level=0.95 if interval is not None else None,
                            calibration_status="not_assessed",
                            physical_status=physical_status,
                            fit_status="normal_diffusion",
                            statistical_status="limited"
                            if interval is not None
                            else "insufficient",
                            failure_codes=()
                            if interval is not None
                            else ("BLOCK_FULL_SEGMENT_DISAGREEMENT",)
                            if disagreement > 0.2
                            else ("BLOCK_STABILITY_FAILURE",)
                            if not stability_passed
                            else ("BOOTSTRAP_UNAVAILABLE",),
                        )
                    )
    diagnostics["fit_diagnostics"] = fit_diagnostics
    diagnostics["selected_lag_windows_ps"] = selected_lags
    diagnostics["msd_series"] = msd_series
    status = (
        "INCONCLUSIVE"
        if not estimates or all(item.diffusion_A2_per_ps is None for item in estimates)
        else "PROVISIONAL_RESULT"
    )
    return DiffusionResult(
        analysis_status=status,
        estimates=tuple(estimates),
        diagnostics=diagnostics,
        resource_estimate_bytes=memory_bytes,
        source_hashes=trajectory.source_hashes,
        qualification=_qualification_summary(trajectory, qualification, estimates),
    )


def _fit_normal_diffusion(
    lag: np.ndarray, msd: np.ndarray, direction: str
) -> dict[str, float | bool]:
    if len(lag) < 20 or np.any(msd <= 0):
        return {
            "diffusion": 0.0,
            "normal": False,
            "r_squared": 0.0,
            "log_log_slope": 0.0,
            "sensitivity": math.inf,
            "fit_start_ps": 0.0,
            "fit_end_ps": 0.0,
        }
    first, last = len(lag) // 4, len(lag)
    x, y = lag[first:last], msd[first:last]
    if len(x) < 20 or x[-1] / x[0] < 3.0:
        return {
            "diffusion": 0.0,
            "normal": False,
            "r_squared": 0.0,
            "log_log_slope": 0.0,
            "sensitivity": math.inf,
            "fit_start_ps": float(x[0]) if len(x) else 0.0,
            "fit_end_ps": float(x[-1]) if len(x) else 0.0,
        }
    slope, intercept = np.polyfit(x, y, 1)
    prediction = slope * x + intercept
    total = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - float(np.sum((y - prediction) ** 2)) / total if total > 0 else 0.0
    log_slope = float(np.polyfit(np.log(x), np.log(y), 1)[0])
    inward = max(1, int(math.ceil(len(x) * 0.1)))
    inner_slopes = [
        float(np.polyfit(x[inward:], y[inward:], 1)[0]),
        float(np.polyfit(x[:-inward], y[:-inward], 1)[0]),
    ]
    factor = 6.0 if direction == "xyz" else 2.0
    diffusion = float(slope / factor)
    sensitivity = (
        max(
            abs(value - slope / factor) / abs(slope / factor)
            for value in (item / factor for item in inner_slopes)
        )
        if slope
        else math.inf
    )
    normal = diffusion > 0 and 0.8 <= log_slope <= 1.2 and r_squared >= 0.98 and sensitivity <= 0.2
    return {
        "diffusion": diffusion,
        "normal": normal,
        "r_squared": r_squared,
        "log_log_slope": log_slope,
        "sensitivity": sensitivity,
        "fit_start_ps": float(x[0]),
        "fit_end_ps": float(x[-1]),
    }


def _select_diagnostic_lag(
    lag: np.ndarray,
    msd: np.ndarray,
    direction: str,
    *,
    maximum_lag_ps: float,
    frame_interval_ps: float,
    diagnostic_frame_count: int,
) -> tuple[float | None, int]:
    minimum_lag = 20 * frame_interval_ps
    if maximum_lag_ps < minimum_lag or diagnostic_frame_count < 102:
        return None, 0
    endpoints = np.linspace(minimum_lag, maximum_lag_ps, num=20)
    available: list[float] = []
    for endpoint in endpoints:
        selected = (lag > 0) & (lag <= endpoint) & np.isfinite(msd)
        fit = _fit_normal_diffusion(lag[selected], msd[selected], direction)
        origins_at_fit = diagnostic_frame_count - np.ceil(
            np.asarray(fit["fit_end_ps"]) / frame_interval_ps
        )
        if bool(fit["normal"]) and origins_at_fit >= 100:
            available.append(float(endpoint))
    return (max(available), len(available)) if available else (None, 0)


def frame_lag_limit_for_block(
    maximum_lag_ps: float, frame_interval_ps: float, block_frames: int
) -> bool:
    return int(math.ceil(maximum_lag_ps / frame_interval_ps)) <= block_frames // 4


def _block_diffusion_values(
    einstein_msd: object,
    universe: object,
    selection: str,
    msd_type: str,
    start_index: int,
    block_frames: int,
    block_count: int,
    selected_tau: float,
    direction: str,
) -> list[float] | None:
    values = []
    for block_index in range(block_count):
        block_start = start_index + block_index * block_frames
        block_stop = block_start + block_frames
        result = einstein_msd(
            universe,
            select=selection,
            msd_type=msd_type,
            fft=True,
        ).run(start=block_start, stop=block_stop, step=1)
        block_lag = np.asarray(result.results.delta_t_values, dtype=float)
        block_msd = np.asarray(result.results.timeseries, dtype=float)
        block_mask = (block_lag > 0) & (block_lag <= selected_tau) & np.isfinite(block_msd)
        block_fit = _fit_normal_diffusion(block_lag[block_mask], block_msd[block_mask], direction)
        if not bool(block_fit["normal"]):
            return None
        values.append(float(block_fit["diffusion"]))
    return values


def _inconclusive_result(
    trajectory: DiffusionTrajectory,
    memory_bytes: int,
    reason: str,
    start_ps: float,
    end_ps: float,
) -> DiffusionResult:
    estimate = DiffusionEstimate(
        species="unresolved",
        direction="xyz",
        diffusion_A2_per_ps=None,
        diffusion_m2_per_s=None,
        estimate_kind="full_segment",
        window_start_ps=float(start_ps),
        window_end_ps=max(float(end_ps), float(start_ps) + 1e-12),
        origin_count=0,
        block_count=0,
        standard_error_A2_per_ps=None,
        confidence_interval_A2_per_ps=None,
        confidence_target=None,
        confidence_level=None,
        calibration_status="insufficient",
        physical_status="missing",
        fit_status="unresolved",
        statistical_status="insufficient",
        failure_codes=(reason,),
    )
    return DiffusionResult(
        analysis_status="INCONCLUSIVE",
        estimates=(estimate,),
        diagnostics={"failure_code": reason},
        resource_estimate_bytes=memory_bytes,
        source_hashes=trajectory.source_hashes,
        qualification=_qualification_summary(trajectory, None, (estimate,)),
    )


def _qualification_summary(trajectory, qualification, estimates):
    refs = tuple(trajectory.source_hashes)
    # Reading a trajectory proves input integrity, not that a scheduler attempt
    # finished successfully; execution evidence must come from the execution ledger.
    execution = QualificationEvidence(
        status="missing", reason_codes=("EXECUTION_RECEIPT_NOT_PROVIDED",)
    )
    if qualification is None:
        thermo = QualificationEvidence(
            status="missing", reason_codes=("THERMODYNAMIC_QUALIFICATION_MISSING",)
        )
    else:
        thermo = QualificationEvidence(
            status="passed" if qualification.qualified else "failed",
            evidence_refs=(qualification.source_hash,),
            reason_codes=qualification.failure_codes,
        )
    statistics_passed = all(item.statistical_status == "adequate" for item in estimates)
    statistics = QualificationEvidence(
        status="passed" if statistics_passed else "missing",
        evidence_refs=refs if statistics_passed else (),
        reason_codes=() if statistics_passed else ("STATISTICAL_EVIDENCE_INSUFFICIENT",),
    )
    return DiffusionQualificationSummary(
        execution=execution,
        thermodynamic=thermo,
        phase=QualificationEvidence(
            status="missing", reason_codes=("PHASE_EVIDENCE_NOT_PROVIDED",)
        ),
        statistics=statistics,
        model=QualificationEvidence(
            status="missing", reason_codes=("INDEPENDENT_MODEL_VALIDATION_MISSING",)
        ),
    )
