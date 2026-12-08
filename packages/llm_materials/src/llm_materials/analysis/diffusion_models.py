"""Strict provenance, window, and result contracts for self-diffusion analysis."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import Field, model_validator

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract


class TrajectoryContract(StrictContract):
    time_unit: Literal["ps"]
    length_unit: Literal["angstrom"]
    timestep_ps: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    expected_stride_steps: Annotated[int, Field(gt=0)]
    lammps_type_map: Annotated[dict[Annotated[int, Field(gt=0)], NonEmptyStr], Field(min_length=1)]
    masses_amu: Annotated[
        dict[NonEmptyStr, Annotated[float, Field(gt=0, allow_inf_nan=False)]], Field(min_length=1)
    ]
    cell_relative_tolerance: Annotated[float, Field(gt=0, lt=0.1, allow_inf_nan=False)]
    segment_refs: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    segment_hashes: dict[NonEmptyStr, Sha256Hex]

    @model_validator(mode="after")
    def bind_segments_and_masses(self) -> TrajectoryContract:
        if len(set(self.segment_refs)) != len(self.segment_refs):
            raise ValueError("trajectory segment references must be unique")
        if set(self.segment_hashes) != set(self.segment_refs):
            raise ValueError("trajectory segment hashes must exactly match segment refs")
        if set(self.masses_amu) != set(self.lammps_type_map.values()):
            raise ValueError("trajectory mass map must cover exactly the mapped elements")
        return self


class DiffusionAnalysisParameters(StrictContract):
    selection: NonEmptyStr
    reference_frame: Literal["lab", "mass_center_of_mass", "host_center_of_mass"] = "lab"
    host_species: NonEmptyStr | None = None
    maximum_lag_ps: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    block_length_ps: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    minimum_blocks: Annotated[int, Field(ge=8)] = 8
    bootstrap_samples: Annotated[int, Field(gt=0)] = 1000
    bootstrap_seed: Annotated[int, Field(gt=0, le=2_147_483_647)]
    maximum_working_memory_bytes: Annotated[int, Field(gt=0)]
    window_mode: Literal["pre_registered", "diagnostic_split"]
    window_start_ps: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    window_end_ps: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    diagnostic_fraction: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)] = 0.2

    @model_validator(mode="after")
    def validate_window_and_blocks(self) -> DiffusionAnalysisParameters:
        if self.reference_frame == "host_center_of_mass" and self.host_species is None:
            raise ValueError("host_center_of_mass requires an explicit host species")
        if self.reference_frame != "host_center_of_mass" and self.host_species is not None:
            raise ValueError("host species is only valid for host_center_of_mass")
        if (self.window_start_ps is None) != (self.window_end_ps is None):
            raise ValueError("registered window needs both start and end")
        if self.window_start_ps is not None:
            duration = self.window_end_ps - self.window_start_ps  # type: ignore[operator]
            if duration <= 0:
                raise ValueError("analysis window must have positive duration")
            if self.maximum_lag_ps > duration / (4 * self.minimum_blocks):
                raise ValueError(
                    "lag/block/window relationship cannot meet the required block count"
                )
            if self.block_length_ps < 4 * self.maximum_lag_ps:
                raise ValueError("block length must be at least four times the maximum lag")
            if duration // self.block_length_ps < self.minimum_blocks:
                raise ValueError("registered window does not contain enough complete blocks")
        if self.window_mode == "pre_registered" and self.window_start_ps is None:
            raise ValueError("pre_registered mode requires explicit window bounds")
        return self


class MSDSeries(StrictContract):
    species: NonEmptyStr
    direction: Literal["xyz", "x", "y", "z"]
    lag_time_ps: tuple[float, ...]
    msd_A2: tuple[float, ...]
    origin_count: tuple[int, ...]

    @model_validator(mode="after")
    def validate_series(self) -> MSDSeries:
        if not self.lag_time_ps or not (
            len(self.lag_time_ps) == len(self.msd_A2) == len(self.origin_count)
        ):
            raise ValueError("MSD series arrays must be nonempty and aligned")
        if any(not math.isfinite(value) for value in (*self.lag_time_ps, *self.msd_A2)):
            raise ValueError("MSD series values must be finite")
        if any(
            right <= left
            for left, right in zip(self.lag_time_ps, self.lag_time_ps[1:], strict=False)
        ):
            raise ValueError("MSD lag times must be strictly increasing")
        return self


class DiffusionEstimate(StrictContract):
    species: NonEmptyStr
    direction: Literal["xyz", "x", "y", "z"]
    diffusion_A2_per_ps: float | None
    diffusion_m2_per_s: float | None
    estimate_kind: Literal["full_segment", "block_mean", "replica_mean"]
    window_start_ps: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    window_end_ps: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    origin_count: Annotated[int, Field(ge=0)]
    block_count: Annotated[int, Field(ge=0)]
    standard_error_A2_per_ps: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None
    confidence_interval_A2_per_ps: tuple[float, float] | None
    confidence_target: NonEmptyStr | None
    confidence_level: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)] | None
    calibration_status: Literal["not_assessed", "calibrated", "undercovered", "insufficient"]
    physical_status: Literal["qualified", "unqualified", "missing"]
    fit_status: Literal["normal_diffusion", "unresolved", "invalid"]
    statistical_status: Literal["adequate", "limited", "insufficient"]
    failure_codes: tuple[NonEmptyStr, ...]

    @model_validator(mode="after")
    def bind_units_and_interval(self) -> DiffusionEstimate:
        if (self.diffusion_A2_per_ps is None) != (self.diffusion_m2_per_s is None):
            raise ValueError("native and SI diffusion values must both be present or null")
        if self.diffusion_A2_per_ps is not None and self.diffusion_A2_per_ps <= 0:
            raise ValueError("resolved diffusion coefficients must be positive")
        if self.diffusion_A2_per_ps is not None and (
            not math.isfinite(self.diffusion_A2_per_ps)
            or self.diffusion_m2_per_s is None
            or not math.isclose(
                self.diffusion_m2_per_s,
                self.diffusion_A2_per_ps * 1e-8,
                rel_tol=1e-10,
            )
        ):
            raise ValueError("diffusion unit conversion is inconsistent")
        if (self.confidence_interval_A2_per_ps is None) != (self.confidence_level is None):
            raise ValueError("confidence interval and level must be jointly present")
        if self.confidence_interval_A2_per_ps is not None and (
            self.estimate_kind == "full_segment"
            or self.confidence_target is None
            or "mean of equal-length block" not in self.confidence_target
        ):
            raise ValueError(
                "block confidence intervals cannot be attached to a full-segment estimate"
            )
        if self.confidence_interval_A2_per_ps is not None:
            low, high = self.confidence_interval_A2_per_ps
            invalid = low > high or not all(math.isfinite(value) for value in (low, high))
            if invalid:
                raise ValueError("confidence interval bounds are invalid")
        if self.window_end_ps <= self.window_start_ps:
            raise ValueError("estimate window must have positive duration")
        return self


class QualificationEvidence(StrictContract):
    status: Literal["passed", "failed", "missing", "not_applicable"]
    evidence_refs: tuple[NonEmptyStr, ...] = ()
    reason_codes: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def validate_evidence(self) -> QualificationEvidence:
        if self.status == "passed" and not self.evidence_refs:
            raise ValueError("passed qualification requires evidence references")
        if self.status == "missing" and not self.reason_codes:
            raise ValueError("missing qualification requires a reason code")
        return self


class DiffusionQualificationSummary(StrictContract):
    execution: QualificationEvidence
    thermodynamic: QualificationEvidence
    phase: QualificationEvidence
    statistics: QualificationEvidence
    model: QualificationEvidence


class DiffusionResult(StrictContract):
    analysis_status: Literal["VERIFIED_RESULT", "PROVISIONAL_RESULT", "INCONCLUSIVE"]
    estimates: Annotated[tuple[DiffusionEstimate, ...], Field(min_length=1)]
    diagnostics: dict[NonEmptyStr, object]
    resource_estimate_bytes: Annotated[int, Field(gt=0)]
    source_hashes: Annotated[dict[NonEmptyStr, Sha256Hex], Field(min_length=1)]
    qualification: DiffusionQualificationSummary | None = None

    @model_validator(mode="after")
    def verify_result_claim_level(self) -> DiffusionResult:
        identities = [
            (estimate.species, estimate.direction, estimate.estimate_kind)
            for estimate in self.estimates
        ]
        if len(identities) != len(set(identities)):
            raise ValueError("diffusion result contains duplicate estimate identities")
        if self.analysis_status == "VERIFIED_RESULT" and any(
            estimate.physical_status != "qualified"
            or estimate.statistical_status != "adequate"
            or estimate.calibration_status != "calibrated"
            or estimate.failure_codes
            for estimate in self.estimates
        ):
            raise ValueError("verified diffusion results require qualified calibrated estimates")
        return self
