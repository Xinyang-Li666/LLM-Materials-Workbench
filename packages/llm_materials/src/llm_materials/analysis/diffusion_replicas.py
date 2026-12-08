"""Equal-weighted aggregation of independently prepared diffusion replicas."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import Field, model_validator

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from .diffusion_models import DiffusionEstimate


class DiffusionReplicaPoint(StrictContract):
    replica_id: NonEmptyStr
    parent_restart_hash: Sha256Hex
    velocity_hash: Sha256Hex
    shared_initial_state: bool
    estimate: DiffusionEstimate


class DiffusionReplicaSummary(StrictContract):
    species: NonEmptyStr
    direction: Literal["xyz", "x", "y", "z"]
    estimate_kind: Literal["full_segment", "block_mean", "replica_mean"]
    mean_A2_per_ps: float | None
    mean_m2_per_s: float | None
    standard_error_A2_per_ps: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None
    replica_count: Annotated[int, Field(ge=0)]
    max_pairwise_z: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None
    status: Literal[
        "adequate_but_uncalibrated",
        "low_replica_count",
        "insufficient_replica_count",
        "independence_limited",
        "replica_disagreement",
    ]
    confidence_interval_A2_per_ps: tuple[float, float] | None
    confidence_calibration_status: Literal["not_assessed", "insufficient"]
    failure_codes: tuple[NonEmptyStr, ...]

    @model_validator(mode="after")
    def bind_units(self) -> DiffusionReplicaSummary:
        if (self.mean_A2_per_ps is None) != (self.mean_m2_per_s is None):
            raise ValueError("replica mean native and SI units must be jointly present")
        if self.mean_A2_per_ps is not None and not math.isclose(
            self.mean_m2_per_s, self.mean_A2_per_ps * 1e-8, rel_tol=1e-10
        ):
            raise ValueError("replica mean unit conversion is inconsistent")
        if self.confidence_interval_A2_per_ps is not None:
            raise ValueError("replica interval is unavailable until its calibration is assessed")
        return self


def summarize_diffusion_replicas(
    points: tuple[DiffusionReplicaPoint, ...], *, disagreement_z: float = 3.5
) -> DiffusionReplicaSummary:
    if disagreement_z <= 0 or not math.isfinite(disagreement_z):
        raise ValueError("replica disagreement threshold must be finite and positive")
    if len({point.replica_id for point in points}) != len(points):
        raise ValueError("replica IDs must be unique")
    if not points:
        raise ValueError("replica summary requires at least one estimate")
    identities = {
        (
            point.estimate.species,
            point.estimate.direction,
            point.estimate.estimate_kind,
            point.estimate.window_start_ps,
            point.estimate.window_end_ps,
        )
        for point in points
    }
    if len(identities) != 1:
        raise ValueError("replicas must use the same species, direction, estimate kind, and window")
    if any(
        point.estimate.physical_status != "qualified"
        or point.estimate.fit_status != "normal_diffusion"
        or point.estimate.diffusion_A2_per_ps is None
        for point in points
    ):
        raise ValueError("only physically qualified normal-diffusion estimates can be aggregated")
    identity = next(iter(identities))
    values = [float(point.estimate.diffusion_A2_per_ps) for point in points]
    errors = [point.estimate.standard_error_A2_per_ps for point in points]
    pairwise = [
        _pairwise_z(values[left], errors[left], values[right], errors[right])
        for left in range(len(points))
        for right in range(left + 1, len(points))
        if errors[left] is not None and errors[right] is not None
    ]
    maximum_z = max(pairwise) if pairwise else None
    mean = math.fsum(values) / len(values)
    standard_error = (
        math.sqrt(math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1))
        / math.sqrt(len(values))
        if len(values) > 1
        else None
    )
    shared = any(point.shared_initial_state for point in points)
    duplicate_velocities = len({point.velocity_hash for point in points}) != len(points)
    disagreement = maximum_z is not None and maximum_z > disagreement_z
    if shared or duplicate_velocities:
        status = "independence_limited"
        failures = ("SHARED_INITIAL_STATE",) if shared else ("DUPLICATE_VELOCITY_STATE",)
    elif disagreement:
        status, failures = "replica_disagreement", ("REPLICA_DISAGREEMENT",)
    elif len(points) < 3:
        status, failures = "insufficient_replica_count", ("INSUFFICIENT_REPLICAS",)
    elif len(points) < 8:
        status, failures = "low_replica_count", ("LOW_REPLICA_COUNT",)
    else:
        status, failures = "adequate_but_uncalibrated", ("REPLICA_CI_UNCALIBRATED",)
    return DiffusionReplicaSummary(
        species=identity[0],
        direction=identity[1],
        estimate_kind=identity[2],
        mean_A2_per_ps=None if disagreement else mean,
        mean_m2_per_s=None if disagreement else mean * 1e-8,
        standard_error_A2_per_ps=standard_error,
        replica_count=len(points),
        max_pairwise_z=maximum_z if maximum_z is not None and math.isfinite(maximum_z) else None,
        status=status,
        confidence_interval_A2_per_ps=None,
        confidence_calibration_status="not_assessed" if len(points) >= 3 else "insufficient",
        failure_codes=failures,
    )


def _pairwise_z(
    left: float, left_error: float | None, right: float, right_error: float | None
) -> float:
    if left_error is None or right_error is None:
        return 0.0
    denominator = math.hypot(left_error, right_error)
    difference = abs(left - right)
    if denominator == 0:
        return 0.0 if difference == 0 else math.inf
    return difference / denominator
