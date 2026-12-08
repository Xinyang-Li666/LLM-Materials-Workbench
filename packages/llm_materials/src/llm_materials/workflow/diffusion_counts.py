"""Count scientific work units separately from scheduler submissions and retries."""

from __future__ import annotations

from pydantic import Field

from ..contracts.common import StrictContract
from ..execution.models import ExecutionAttempt, ExecutionTask, NormalizedExecutionState
from .diffusion_models import DiffusionPreparationSnapshot


class DiffusionWorkloadCounts(StrictContract):
    state_points: int = Field(ge=0)
    routes: int = Field(ge=0)
    replicas: int = Field(ge=0)
    stage_instances: int = Field(ge=0)
    planned_tasks: int = Field(ge=0)
    scheduler_jobs: int | None = Field(ge=0)
    submission_attempts: int = Field(ge=0)
    retry_attempts: int = Field(ge=0)


def summarize_diffusion_workload(
    snapshot: DiffusionPreparationSnapshot,
    tasks: tuple[ExecutionTask, ...],
    attempts: tuple[ExecutionAttempt, ...] = (),
) -> DiffusionWorkloadCounts:
    cases = snapshot.cases
    states = {
        (
            case.state.elements,
            case.state.temperature_K,
            case.state.pressure_GPa,
            tuple(sorted(case.composition.items())),
        )
        for case in cases
    }
    route_replicas = {
        (case.case_id, case.parameters.protocol.value, seed)
        for case in cases
        for seed in case.parameters.replica_seeds
    }
    task_ids = {task.task_id for task in tasks}
    if any(attempt.task_id not in task_ids for attempt in attempts):
        raise ValueError("diffusion attempt references a task outside the frozen worklist")
    return DiffusionWorkloadCounts(
        state_points=len(states),
        routes=len({(case.case_id, case.parameters.protocol.value) for case in cases}),
        replicas=len(route_replicas),
        stage_instances=len(tasks),
        planned_tasks=len(tasks),
        scheduler_jobs=(
            None
            if any(
                attempt.scheduler_job_id is None
                and attempt.normalized_state
                in {
                    NormalizedExecutionState.SUBMISSION_UNCERTAIN,
                    NormalizedExecutionState.NEEDS_ATTENTION,
                }
                for attempt in attempts
            )
            else len({attempt.scheduler_job_id for attempt in attempts if attempt.scheduler_job_id})
        ),
        submission_attempts=len(attempts),
        retry_attempts=sum(a.retry_index > 0 for a in attempts),
    )
