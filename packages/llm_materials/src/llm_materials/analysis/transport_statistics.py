"""Deterministic plateau diagnostics; flatness alone is not convergence."""

from __future__ import annotations

import numpy as np


def evaluate_plateau(
    integral,
    pair_counts,
    *,
    start,
    stop,
    adjacent_start,
    adjacent_stop,
    abs_tol,
    rel_tol,
    minimum_pairs,
):
    values = np.asarray(integral, dtype=float)
    counts = np.asarray(pair_counts)
    if not (
        0 <= start + 2 <= stop <= adjacent_start
        and adjacent_start + 2 <= adjacent_stop <= len(values)
    ):
        raise ValueError("invalid plateau windows")
    window = values[start:stop]
    estimate = window.mean(axis=0)
    tolerance = abs_tol + rel_tol * abs(estimate)
    ranges = np.ptp(window, axis=0)
    drift = abs(np.polyfit(np.arange(len(window)), window, 1)[0]) * (len(window) - 1)
    adjacent_difference = abs(values[adjacent_start:adjacent_stop].mean(axis=0) - estimate)
    passed_channels = (
        (ranges <= tolerance) & (drift <= tolerance) & (adjacent_difference <= tolerance)
    )
    supported = bool(np.all(counts[start:adjacent_stop] >= minimum_pairs))
    return dict(
        estimate=estimate.tolist(),
        ranges=ranges.tolist(),
        drift=drift.tolist(),
        adjacent_difference=adjacent_difference.tolist(),
        channels_passed=passed_channels.tolist(),
        supported=supported,
        passed=bool(np.all(passed_channels) and supported),
    )
