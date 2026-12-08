"""Green–Kubo scalar-channel correlations and explicit metal-to-SI integrals."""

from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid

from .transport_models import transport_sampling_axis

KB = 1.380649e-23
EV = 1.602176634e-19


def correlate_channels(values, max_lag: int, *, mean=None):
    data = np.asarray(values, dtype=float)
    if (
        data.ndim != 2
        or data.shape[1] != 3
        or len(data) < 2
        or not np.isfinite(data).all()
        or type(max_lag) is not int
        or not 0 <= max_lag < len(data)
    ):
        raise ValueError("need finite three-channel series and valid maximum lag")
    center = data.mean(axis=0) if mean is None else np.asarray(mean, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("mean must contain three finite components")
    centered = data - center
    n = len(data)
    size = 1 << (2 * n - 1).bit_length()
    transformed = np.fft.rfft(centered, n=size, axis=0)
    sums = np.fft.irfft(transformed.conj() * transformed, n=size, axis=0)[: max_lag + 1]
    return sums / np.arange(n, n - max_lag - 1, -1)[:, None]


def integrate_channels(
    correlation, dt_ps, volume_A3, temperature_K, property_kind, *, current_definition="extensive"
):
    data = np.asarray(correlation, dtype=float)
    if data.ndim != 2 or data.shape[1] != 3 or not np.isfinite(data).all():
        raise ValueError("correlation must have three finite channels")
    if any(not np.isfinite(v) or v <= 0 for v in (dt_ps, volume_A3, temperature_K)):
        raise ValueError("time, volume and temperature must be finite and positive")
    if property_kind == "thermal_conductivity":
        if current_definition == "extensive":
            # J is eV * angstrom / ps: A^2 / (ps * A^3) = 1e22 / (m * s).
            factor = EV**2 * 1e22 / (volume_A3 * KB * temperature_K**2)
        elif current_definition == "density":
            factor = EV**2 * 1e22 * volume_A3 / (KB * temperature_K**2)
        else:
            raise ValueError("unknown heat-current definition")
    elif property_kind == "shear_viscosity":
        # bar^2 * ps * angstrom^3 = 1e-32 Pa^2 s m^3.
        factor = volume_A3 * 1e-32 / (KB * temperature_K)
    else:
        raise ValueError("unsupported transport property")
    return cumulative_trapezoid(data, dx=dt_ps, axis=0, initial=0) * factor


def summarize_replicas(estimates):
    data = np.asarray(estimates, dtype=float)
    if data.ndim != 2 or data.shape[1] != 3 or not len(data) or not np.isfinite(data).all():
        raise ValueError("need finite per-replica three-component estimates")
    means = data.mean(axis=1)
    n = len(data)
    return {
        "replica_count": n,
        "components": data.mean(axis=0).tolist(),
        "mean": float(means.mean()),
        "component_standard_deviation": data.std(axis=0, ddof=1).tolist() if n > 1 else None,
        "component_standard_error": (data.std(axis=0, ddof=1) / np.sqrt(n)).tolist()
        if n > 1
        else None,
        "mean_standard_deviation": float(means.std(ddof=1)) if n > 1 else None,
        "mean_standard_error": float(means.std(ddof=1) / np.sqrt(n)) if n > 1 else None,
    }


def analyze_transport(series, parameters, qualifications):
    """Analyze every physical replica without selecting attractive plateau curves."""
    from .transport_statistics import evaluate_plateau

    p = parameters
    qualification_map = {q.source_hash: q for q in qualifications}
    if len(qualification_map) != len(qualifications):
        raise ValueError("duplicate qualifications")
    sources = [s.contract.source_hash for s in series]
    if len(set(sources)) != len(sources) or set(sources) != set(qualification_map):
        raise ValueError("qualification sources must match unique production sources")
    groups = {}
    for item in series:
        groups.setdefault(item.contract.replica_id, []).append(item)
    if not groups:
        raise ValueError("no production series")
    if sum(len(s.times_ps) * (14 * 64 + 6 * 128) for s in series) > p.memory_budget_bytes:
        raise ValueError("total transport memory budget exceeded")
    identities = {(q.model_hash, q.recipe_hash) for q in qualifications}
    if len(identities) != 1:
        raise ValueError("production sources must share model and recipe identity")
    initial_states = [items[0].contract.initial_state_hash for items in groups.values()]
    failures = set()
    if len(set(initial_states)) != len(initial_states):
        failures.add("DUPLICATE_INITIAL_STATE")
    if len(groups) != p.replicas:
        failures.add("INCOMPLETE_REPLICAS")
    diagnostics, segment_diagnostics, eligible_estimates, temperatures = [], [], [], []
    for replica_id, segments in groups.items():
        segments = sorted(segments, key=lambda item: item.contract.first_step)
        for previous, current in zip(segments[:-1], segments[1:], strict=True):
            if previous.times_ps[-1] >= current.times_ps[0]:
                raise ValueError("restart segments overlap in replica time")
        codes, correlations, weights, integrals, blocks = set(), [], [], [], []
        scaled_correlations = []
        replica_temperatures = []
        replica_dt = None
        replica_recipe = None
        for s in segments:
            c, q = s.contract, qualification_map[s.contract.source_hash]
            if c.initial_state_hash != segments[0].contract.initial_state_hash:
                raise ValueError("restart segments must retain their replica initial identity")
            if replica_recipe is None:
                replica_recipe = (q.recipe_hash, q.model_hash)
            if replica_recipe != (q.recipe_hash, q.model_hash):
                raise ValueError("replica segments changed recipe/model")
            if p.property_kind not in c.properties:
                raise ValueError("requested observable missing")
            dt = c.sample_every * c.timestep_ps
            if replica_dt is None:
                replica_dt = dt
            if not np.isclose(dt, replica_dt, rtol=1e-12, atol=0):
                raise ValueError("segments changed sampling interval")
            data = np.asarray(
                s.heat_current if p.property_kind == "thermal_conductivity" else s.shear_pressure,
                dtype=float,
            )
            times = np.asarray(s.times_ps)
            n = len(times)
            last_step = (
                c.last_step
                if c.last_step is not None
                else c.first_step + (c.expected_samples - 1) * c.sample_every
            )
            expected = np.asarray(
                transport_sampling_axis(c.first_step, last_step, c.sample_every), dtype=float
            ) * c.timestep_ps
            if (
                n != c.expected_samples
                or data.shape != (n, 3)
                or not np.allclose(times, expected, rtol=1e-12, atol=1e-12)
            ):
                raise ValueError("invalid transport time/observable contract")
            if n <= p.max_lag:
                raise ValueError("series too short for frozen maximum lag")
            if n * (3 * 64 + 6 * 128) > p.memory_budget_bytes:
                raise ValueError("correlation memory budget exceeded")
            raw = np.array([s.temperature_K, s.energy_eV, s.volume_A3, s.pressure_bar])
            if raw.shape != (4, n) or not np.isfinite(raw).all():
                raise ValueError("invalid physical diagnostics")
            temp, energy, volume, pressure = raw
            if np.any(temp <= 0) or np.any(volume <= 0):
                raise ValueError("invalid volume/temperature")
            T, V = float(temp.mean()), float(volume.mean())
            replica_temperatures.extend(temp.tolist())
            if not q.cell_qualified:
                codes.add("CELL_UNQUALIFIED")
            if np.max(abs(volume / V - 1)) > p.max_volume_relative_deviation:
                codes.add("CELL_NOT_FIXED")
            if abs(T - p.target_temperature_K) > p.max_temperature_deviation_K:
                codes.add("TEMPERATURE_OUT_OF_RANGE")
            if abs(pressure.mean() - p.target_pressure_bar) > p.max_pressure_deviation_bar:
                codes.add("PRESSURE_OUT_OF_RANGE")
            drift = abs(np.polyfit(times - times[0], energy / c.atom_count, 1)[0])
            if drift > p.max_energy_drift_eV_per_atom_ps:
                codes.add("ENERGY_DRIFT")
            if q.phase_review == "unchecked":
                codes.add("PHASE_REVIEW_REQUIRED")
            elif q.phase_review == "phase_changed_or_inapplicable":
                codes.add("PHASE_INAPPLICABLE")
            if p.property_kind == "thermal_conductivity" and not q.heat_current_applicable:
                codes.add("HEAT_CURRENT_UNQUALIFIED")
            if q.timestep_evidence_hash is None or q.sampling_evidence_hash is None:
                codes.add("DISCRETIZATION_UNVERIFIED")
            if np.any(data.var(axis=0) <= 0):
                codes.add("INSUFFICIENT_FLUCTUATIONS")
            mean = data.mean(axis=0)
            correlation = correlate_channels(data, p.max_lag)
            weight = np.arange(n, n - p.max_lag - 1, -1)
            integral = integrate_channels(
                correlation, dt, V, T, p.property_kind, current_definition=c.current_definition
            )
            uncentered = correlate_channels(data, p.max_lag, mean=np.zeros(3))
            uncentered_integral = integrate_channels(
                uncentered, dt, V, T, p.property_kind, current_definition=c.current_definition
            )
            correlations.append(correlation)
            weights.append(weight)
            integrals.append(integral)
            factor = integrate_channels(
                np.ones((2, 3)),
                1.0,
                V,
                T,
                p.property_kind,
                current_definition=c.current_definition,
            )[-1]
            scaled_correlations.append(correlation * factor)
            for start in range(0, n - p.block_length + 1, p.block_length):
                block_corr = correlate_channels(
                    data[start : start + p.block_length], p.max_lag, mean=mean
                )
                block_int = integrate_channels(
                    block_corr, dt, V, T, p.property_kind, current_definition=c.current_definition
                )
                blocks.append(block_int[p.window_start : p.window_stop].mean(axis=0))
            segment_diagnostics.append(
                dict(
                    replica_id=replica_id,
                    segment_id=c.segment_id,
                    source_hash=c.source_hash,
                    observable_mean=mean.tolist(),
                    uncentered_integral=uncentered_integral.tolist(),
                    temperature_K=T,
                    volume_A3=V,
                    energy_drift=float(drift),
                )
            )
        # Correlations are weighted by valid within-segment pairs at each lag.
        count = np.sum(weights, axis=0)
        correlation = np.sum(
            [x * w[:, None] for x, w in zip(correlations, weights, strict=True)], axis=0
        )
        correlation /= count[:, None]
        # Weight same-lag valid pairs, including each segment's physical prefactor.
        scaled_correlation = (
            np.sum(
                [x * w[:, None] for x, w in zip(scaled_correlations, weights, strict=True)], axis=0
            )
            / count[:, None]
        )
        integral = cumulative_trapezoid(scaled_correlation, dx=replica_dt, axis=0, initial=0)
        plateau = evaluate_plateau(
            integral,
            count,
            start=p.window_start,
            stop=p.window_stop,
            adjacent_start=p.adjacent_start,
            adjacent_stop=p.adjacent_stop,
            abs_tol=p.absolute_tolerance_SI,
            rel_tol=p.relative_tolerance,
            minimum_pairs=p.minimum_pairs,
        )
        if not plateau["passed"]:
            codes.add("NO_INTEGRAL_PLATEAU" if plateau["supported"] else "INSUFFICIENT_SAMPLING")
        block_summary = summarize_replicas(np.asarray(blocks)) if blocks else None
        if len(blocks) < p.minimum_blocks:
            codes.add("INSUFFICIENT_SAMPLING")
        physical_codes = codes - {
            "NO_INTEGRAL_PLATEAU",
            "INSUFFICIENT_SAMPLING",
            "DISCRETIZATION_UNVERIFIED",
            "PHASE_REVIEW_REQUIRED",
        }
        if not physical_codes:
            eligible_estimates.append(plateau["estimate"])
        failures.update(codes)
        temperatures.append(float(np.mean(replica_temperatures)))
        diagnostics.append(
            dict(
                replica_id=replica_id,
                correlation=correlation.tolist(),
                integral=integral.tolist(),
                lag_ps=(np.arange(p.max_lag + 1) * replica_dt).tolist(),
                plateau=plateau,
                failure_codes=sorted(codes),
                block_summary=block_summary,
                block_error_status="conditional; correlated blocks not calibrated",
            )
        )
    if max(temperatures) - min(temperatures) > p.max_replica_temperature_spread_K:
        failures.add("REPLICA_TEMPERATURE_DISAGREEMENT")
    summary = summarize_replicas(np.array(eligible_estimates)) if eligible_estimates else None
    if len(eligible_estimates) > 1:
        estimates = np.asarray(eligible_estimates)
        difference = np.ptp(estimates, axis=0)
        if np.any(
            difference
            > p.replica_absolute_tolerance_SI
            + p.replica_relative_tolerance * abs(estimates.mean(axis=0))
        ):
            failures.add("REPLICA_DISAGREEMENT")
    return dict(
        property_kind=p.property_kind,
        components=["xx", "yy", "zz"]
        if p.property_kind == "thermal_conductivity"
        else ["xy", "xz", "yz"],
        unit="W/(m*K)" if p.property_kind == "thermal_conductivity" else "Pa*s",
        replicas=diagnostics,
        segments=segment_diagnostics,
        diagnostic_summary=summary,
        formal_summary=summary if not failures else None,
        failure_codes=sorted(failures),
        mean_definition="three-component arithmetic mean; isotropy not assumed",
    )
