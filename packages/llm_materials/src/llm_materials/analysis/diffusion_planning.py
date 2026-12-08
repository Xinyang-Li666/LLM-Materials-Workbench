"""Preflight feasibility checks for a frozen self-diffusion sampling plan."""

from __future__ import annotations

import math

from pydantic import Field

from ..contracts.common import StrictContract
from .diffusion_models import DiffusionAnalysisParameters


class DiffusionSamplingPlan(StrictContract):
    timestep_ps: float = Field(gt=0, allow_inf_nan=False)
    production_steps: int = Field(gt=0)
    production_start_step: int = Field(ge=0)
    stride_steps: int = Field(gt=0)
    replica_count: int = Field(ge=1)


class DiffusionPlanAssessment(StrictContract):
    expected_frames: int = Field(ge=0)
    available_estimation_frames: int = Field(ge=0)
    complete_blocks_per_replica: int = Field(ge=0)
    ci_feasible: bool
    reason_codes: tuple[str, ...]
    suggestions: tuple[str, ...]


def assess_diffusion_analysis_plan(
    plan: DiffusionSamplingPlan, parameters: DiffusionAnalysisParameters
) -> DiffusionPlanAssessment:
    interval = plan.timestep_ps * plan.stride_steps
    total_duration = plan.timestep_ps * plan.production_steps
    run_end_step = plan.production_start_step + plan.production_steps
    first_sample_step = (
        (plan.production_start_step + plan.stride_steps - 1) // plan.stride_steps
    ) * plan.stride_steps
    last_sample_step = (run_end_step // plan.stride_steps) * plan.stride_steps
    frames = (
        max(0, (last_sample_step - first_sample_step) // plan.stride_steps + 1)
        if first_sample_step <= last_sample_step
        else 0
    )
    first_sample_ps = first_sample_step * plan.timestep_ps
    if parameters.window_mode == "pre_registered":
        start, end = parameters.window_start_ps, parameters.window_end_ps
        assert start is not None and end is not None
        # Avoid dropping a boundary sample due to binary float representations
        # such as (1.2 - 0.3) / 0.1 evaluating just below 9.
        tolerance = 1e-10
        available = max(
            0,
            min(frames, math.floor((end - first_sample_ps) / interval + tolerance) + 1)
            - max(0, math.ceil((start - first_sample_ps) / interval - tolerance)),
        )
    else:
        diagnostic_frames = max(2, math.ceil(frames * parameters.diagnostic_fraction))
        available = max(
            0, frames - diagnostic_frames - math.ceil(parameters.maximum_lag_ps / interval)
        )
    window_duration = max(0.0, (available - 1) * interval)
    block_count = math.floor(window_duration / parameters.block_length_ps)
    feasible = (
        available >= 3
        and parameters.block_length_ps >= 4 * parameters.maximum_lag_ps
        and block_count >= parameters.minimum_blocks
    )
    reasons = () if feasible else ("INSUFFICIENT_PRODUCTION_FOR_REGISTERED_STATISTICS",)
    suggestions = (
        ()
        if feasible
        else (
            (
                "Increase production duration above "
                f"{parameters.window_end_ps or total_duration:g} ps or revise the analysis "
                "window/lag with user approval."
            ),
        )
    )
    return DiffusionPlanAssessment(
        expected_frames=frames,
        available_estimation_frames=available,
        complete_blocks_per_replica=block_count,
        ci_feasible=feasible,
        reason_codes=reasons,
        suggestions=suggestions,
    )
