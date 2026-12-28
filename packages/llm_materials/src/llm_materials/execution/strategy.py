"""Explicit scheduling semantics and capability checks before preparation."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from llm_materials.contracts.common import StrictContract

from .models import BatchType, ExecutionProfile


class ExecutionStrategyUnavailable(ValueError):
    """Requested scheduling semantics cannot be guaranteed by this backend."""


class ExecutionStrategyRequest(StrictContract):
    mode: Literal["sliding_window", "scheduler_array"] = "sliding_window"
    max_unfinished: Annotated[int, Field(strict=True, ge=1)] | None = None
    max_running: Annotated[int, Field(strict=True, ge=1)] | None = None

    @model_validator(mode="after")
    def validate_limit_semantics(self) -> "ExecutionStrategyRequest":
        if self.mode == "sliding_window":
            if self.max_unfinished is None or self.max_running is not None:
                raise ValueError("sliding_window requires only max_unfinished (queued + running)")
        elif self.max_running is None or self.max_unfinished is not None:
            raise ValueError("scheduler_array requires only max_running (scheduler-side limit)")
        return self


def resolve_execution_strategy(
    profile: ExecutionProfile, request: ExecutionStrategyRequest
) -> ExecutionStrategyRequest:
    """Fail closed without silently converting array intent into ordinary submissions.

    The optional array adapter adds the limit to DPDispatcher's generated
    directive and queries each element using DPDispatcher's existing API.
    """
    if (
        profile.batch_type is BatchType.SHELL
        and profile.context_type.value == "LocalContext"
        and request.mode == "sliding_window"
        and request.max_unfinished == 1
    ):
        return request
    if profile.batch_type is not BatchType.SLURM:
        raise ExecutionStrategyUnavailable(
            f"execution backend {profile.batch_type.value} has not been validated"
        )
    if request.mode == "scheduler_array":
        from importlib.metadata import version

        # New dependency versions need a focused adapter contract test before use.
        if version("dpdispatcher") != "1.0.3":
            raise ExecutionStrategyUnavailable(
                "scheduler_array requires validated DPDispatcher 1.0.3"
            )
        from .array_backend import bounded_array_machine_class

        bounded_array_machine_class()
    return request



def ordinary_submission_preview(
    strategy: ExecutionStrategyRequest,
    *,
    task_count: int,
    project_occupied: int,
    project_limit: int | None,
    has_dependencies: bool,
) -> dict[str, int | str | bool | None] | None:
    """Describe the first wave of a newly prepared ordinary batch."""
    if strategy.mode != "sliding_window":
        return None
    assert strategy.max_unfinished is not None
    available = strategy.max_unfinished
    if project_limit is not None:
        available = min(available, max(0, project_limit - project_occupied))
    first_wave = min(task_count, available)
    refill = first_wave < task_count
    return {
        "recommended_route": (
            "review_dependencies" if has_dependencies else "sliding_window" if refill else "direct"
        ),
        "task_count": task_count,
        "batch_max_unfinished": strategy.max_unfinished,
        "project_max_unfinished": project_limit,
        "project_occupied_slots": project_occupied,
        "available_slots": available,
        "first_wave_count": None if has_dependencies else first_wave,
        "refill_required": None if has_dependencies else refill,
    }
