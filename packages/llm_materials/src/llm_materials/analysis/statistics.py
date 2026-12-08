"""Deterministic statistics for correlated trajectories and replicas."""

from __future__ import annotations

import math
import random
from enum import StrEnum
from typing import Annotated

from pydantic import Field, field_validator, model_validator

from ..contracts.common import NonEmptyStr, StrictContract


class EstimateStatus(StrEnum):
    PASSED = "PASSED"
    INSUFFICIENT_SAMPLING = "INSUFFICIENT_SAMPLING"
    REPLICA_DISAGREEMENT = "REPLICA_DISAGREEMENT"


class SampleWindow(StrictContract):
    start: Annotated[int, Field(ge=0)]
    stop: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def require_ordered_window(self) -> SampleWindow:
        if self.stop < self.start:
            raise ValueError("sample window stop must not precede start")
        return self


class ConfidenceInterval(StrictContract):
    lower: float
    upper: float
    confidence_level: Annotated[float, Field(gt=0, lt=1)]

    @model_validator(mode="after")
    def validate_bounds(self) -> ConfidenceInterval:
        if not math.isfinite(self.lower) or not math.isfinite(self.upper):
            raise ValueError("confidence interval bounds must be finite")
        if self.upper < self.lower:
            raise ValueError("confidence interval upper bound precedes lower bound")
        return self


class BlockMeanResult(StrictContract):
    status: EstimateStatus
    mean: float | None
    standard_error: float | None
    block_length: int
    block_count: int
    block_means: tuple[float, ...]
    window: SampleWindow
    failure_codes: tuple[NonEmptyStr, ...]


class AutocorrelationResult(StrictContract):
    status: EstimateStatus
    values: tuple[float, ...]
    max_lag: int
    window: SampleWindow
    failure_codes: tuple[NonEmptyStr, ...]


class EffectiveSampleSizeResult(StrictContract):
    status: EstimateStatus
    sample_count: int
    integrated_autocorrelation_time: float | None
    effective_sample_size: float | None
    max_lag: int
    window: SampleWindow
    failure_codes: tuple[NonEmptyStr, ...]


class BootstrapMeanResult(StrictContract):
    status: EstimateStatus
    estimate: float | None
    standard_error: float | None
    confidence_interval: ConfidenceInterval | None
    block_length: int
    resamples: int
    seed: int
    window: SampleWindow
    failure_codes: tuple[NonEmptyStr, ...]


class ReplicaEstimate(StrictContract):
    replica_id: NonEmptyStr
    value: float
    standard_error: Annotated[float, Field(ge=0)]
    sample_count: Annotated[int, Field(ge=1)]

    @field_validator("value", "standard_error")
    @classmethod
    def require_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("replica value and standard_error must be finite")
        return value


class ReplicaSummary(StrictContract):
    status: EstimateStatus
    estimate: float | None
    standard_error: float | None
    replicas: tuple[ReplicaEstimate, ...]
    disagreement_z: float
    max_pairwise_z: float | None
    failure_codes: tuple[NonEmptyStr, ...]


def block_mean(
    values: tuple[float, ...],
    *,
    block_length: int,
    window: SampleWindow | None = None,
    min_blocks: int = 4,
) -> BlockMeanResult:
    if block_length < 1:
        raise ValueError("block_length must be at least one")
    if min_blocks < 2:
        raise ValueError("min_blocks must be at least two")
    selected, resolved_window = _select(values, window)
    block_count = len(selected) // block_length
    if block_count < min_blocks:
        return BlockMeanResult(
            status=EstimateStatus.INSUFFICIENT_SAMPLING,
            mean=None,
            standard_error=None,
            block_length=block_length,
            block_count=block_count,
            block_means=(),
            window=resolved_window,
            failure_codes=("INSUFFICIENT_SAMPLING",),
        )
    means = tuple(
        _mean(selected[index : index + block_length])
        for index in range(0, block_count * block_length, block_length)
    )
    return BlockMeanResult(
        status=EstimateStatus.PASSED,
        mean=_mean(means),
        standard_error=_sample_standard_deviation(means) / math.sqrt(block_count),
        block_length=block_length,
        block_count=block_count,
        block_means=means,
        window=resolved_window,
        failure_codes=(),
    )


def autocorrelation(
    values: tuple[float, ...],
    *,
    max_lag: int,
    window: SampleWindow | None = None,
) -> AutocorrelationResult:
    if max_lag < 0:
        raise ValueError("max_lag must be non-negative")
    selected, resolved_window = _select(values, window)
    if len(selected) < 2 or max_lag >= len(selected):
        return AutocorrelationResult(
            status=EstimateStatus.INSUFFICIENT_SAMPLING,
            values=(),
            max_lag=max_lag,
            window=resolved_window,
            failure_codes=("INSUFFICIENT_SAMPLING",),
        )
    mean = _mean(selected)
    deviations = tuple(value - mean for value in selected)
    denominator = sum(value * value for value in deviations)
    if denominator == 0:
        correlations = (1.0, *(0.0 for _ in range(max_lag)))
    else:
        correlations = tuple(
            sum(
                deviations[index] * deviations[index + lag]
                for index in range(len(selected) - lag)
            )
            / denominator
            for lag in range(max_lag + 1)
        )
    return AutocorrelationResult(
        status=EstimateStatus.PASSED,
        values=correlations,
        max_lag=max_lag,
        window=resolved_window,
        failure_codes=(),
    )


def effective_sample_size(
    values: tuple[float, ...],
    *,
    max_lag: int,
    window: SampleWindow | None = None,
) -> EffectiveSampleSizeResult:
    correlation = autocorrelation(values, max_lag=max_lag, window=window)
    sample_count = correlation.window.stop - correlation.window.start
    if correlation.status is not EstimateStatus.PASSED:
        return EffectiveSampleSizeResult(
            status=EstimateStatus.INSUFFICIENT_SAMPLING,
            sample_count=sample_count,
            integrated_autocorrelation_time=None,
            effective_sample_size=None,
            max_lag=max_lag,
            window=correlation.window,
            failure_codes=correlation.failure_codes,
        )
    positive_sum = 0.0
    for value in correlation.values[1:]:
        if value <= 0:
            break
        positive_sum += value
    autocorrelation_time = max(1.0, 1.0 + 2.0 * positive_sum)
    effective = min(float(sample_count), max(1.0, sample_count / autocorrelation_time))
    return EffectiveSampleSizeResult(
        status=EstimateStatus.PASSED,
        sample_count=sample_count,
        integrated_autocorrelation_time=autocorrelation_time,
        effective_sample_size=effective,
        max_lag=max_lag,
        window=correlation.window,
        failure_codes=(),
    )


def moving_block_bootstrap_mean(
    values: tuple[float, ...],
    *,
    block_length: int,
    resamples: int,
    seed: int,
    confidence_level: float = 0.95,
    window: SampleWindow | None = None,
    min_blocks: int = 4,
) -> BootstrapMeanResult:
    if block_length < 1:
        raise ValueError("block_length must be at least one")
    if resamples < 2:
        raise ValueError("resamples must be at least two")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between zero and one")
    if min_blocks < 2:
        raise ValueError("min_blocks must be at least two")
    selected, resolved_window = _select(values, window)
    if len(selected) // block_length < min_blocks:
        return BootstrapMeanResult(
            status=EstimateStatus.INSUFFICIENT_SAMPLING,
            estimate=None,
            standard_error=None,
            confidence_interval=None,
            block_length=block_length,
            resamples=resamples,
            seed=seed,
            window=resolved_window,
            failure_codes=("INSUFFICIENT_SAMPLING",),
        )
    generator = random.Random(seed)
    sample_count = len(selected)
    bootstrap_means: list[float] = []
    for _ in range(resamples):
        sample: list[float] = []
        while len(sample) < sample_count:
            start = generator.randrange(sample_count)
            sample.extend(
                selected[(start + offset) % sample_count] for offset in range(block_length)
            )
        bootstrap_means.append(_mean(tuple(sample[:sample_count])))
    sorted_means = sorted(bootstrap_means)
    tail = (1.0 - confidence_level) / 2.0
    return BootstrapMeanResult(
        status=EstimateStatus.PASSED,
        estimate=_mean(selected),
        standard_error=_sample_standard_deviation(tuple(bootstrap_means)),
        confidence_interval=ConfidenceInterval(
            lower=_quantile(sorted_means, tail),
            upper=_quantile(sorted_means, 1.0 - tail),
            confidence_level=confidence_level,
        ),
        block_length=block_length,
        resamples=resamples,
        seed=seed,
        window=resolved_window,
        failure_codes=(),
    )


def summarize_replicas(
    replicas: tuple[ReplicaEstimate, ...],
    *,
    disagreement_z: float,
) -> ReplicaSummary:
    if disagreement_z <= 0 or not math.isfinite(disagreement_z):
        raise ValueError("disagreement_z must be finite and positive")
    if len(replicas) < 2:
        return ReplicaSummary(
            status=EstimateStatus.INSUFFICIENT_SAMPLING,
            estimate=None,
            standard_error=None,
            replicas=replicas,
            disagreement_z=disagreement_z,
            max_pairwise_z=None,
            failure_codes=("INSUFFICIENT_REPLICAS",),
        )
    replica_ids = [item.replica_id for item in replicas]
    if len(replica_ids) != len(set(replica_ids)):
        raise ValueError("replica_id values must be unique")
    pairwise_z = tuple(
        _pairwise_z(left, right)
        for index, left in enumerate(replicas)
        for right in replicas[index + 1 :]
    )
    maximum_z = max(pairwise_z)
    if not math.isfinite(maximum_z):
        return ReplicaSummary(
            status=EstimateStatus.REPLICA_DISAGREEMENT,
            estimate=None,
            standard_error=None,
            replicas=replicas,
            disagreement_z=disagreement_z,
            max_pairwise_z=None,
            failure_codes=("REPLICA_DISAGREEMENT", "ZERO_UNCERTAINTY_CONFLICT"),
        )
    if maximum_z > disagreement_z:
        return ReplicaSummary(
            status=EstimateStatus.REPLICA_DISAGREEMENT,
            estimate=None,
            standard_error=None,
            replicas=replicas,
            disagreement_z=disagreement_z,
            max_pairwise_z=maximum_z,
            failure_codes=("REPLICA_DISAGREEMENT",),
        )
    if all(item.standard_error == 0 for item in replicas):
        estimate = _mean(tuple(item.value for item in replicas))
        standard_error = 0.0
    else:
        positive_errors = [item.standard_error for item in replicas if item.standard_error > 0]
        floor = min(positive_errors) if positive_errors else 1.0
        weights = tuple(1.0 / max(item.standard_error, floor) ** 2 for item in replicas)
        total_weight = sum(weights)
        estimate = sum(
            weight * item.value for weight, item in zip(weights, replicas, strict=True)
        ) / total_weight
        standard_error = math.sqrt(1.0 / total_weight)
    return ReplicaSummary(
        status=EstimateStatus.PASSED,
        estimate=estimate,
        standard_error=standard_error,
        replicas=replicas,
        disagreement_z=disagreement_z,
        max_pairwise_z=maximum_z,
        failure_codes=(),
    )


def _select(
    values: tuple[float, ...], window: SampleWindow | None
) -> tuple[tuple[float, ...], SampleWindow]:
    if any(not math.isfinite(value) for value in values):
        raise ValueError("statistical samples must be finite")
    resolved = window or SampleWindow(start=0, stop=len(values))
    if resolved.stop > len(values):
        raise ValueError("sample window exceeds the available values")
    return values[resolved.start : resolved.stop], resolved


def _mean(values: tuple[float, ...]) -> float:
    return math.fsum(values) / len(values)


def _sample_standard_deviation(values: tuple[float, ...]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return math.sqrt(math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1))


def _quantile(sorted_values: list[float], probability: float) -> float:
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def _pairwise_z(left: ReplicaEstimate, right: ReplicaEstimate) -> float:
    denominator = math.hypot(left.standard_error, right.standard_error)
    difference = abs(left.value - right.value)
    if denominator == 0:
        return 0.0 if difference == 0 else math.inf
    return difference / denominator
