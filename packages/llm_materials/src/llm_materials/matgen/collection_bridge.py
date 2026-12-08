"""Map verified collected trajectories to the existing LLM-MatGen review API."""

from pathlib import Path, PurePosixPath

from llm_materials.execution.collection import LocalSyncReceipt

from .models import (
    SamplingMethod,
    TrajectoryCheck,
    TrajectoryInputFormat,
    TrajectoryReviewRequest,
)


def trajectory_request_from_receipt(
    *,
    workspace_root: Path,
    receipt: LocalSyncReceipt,
    trajectory_file: str,
    request_id: str,
    input_format: TrajectoryInputFormat,
    element_map: dict[int, str],
    checks: set[TrajectoryCheck],
    sampling_method: SamplingMethod,
    sample_count: int,
    seed: int,
    output_root: str,
    reference_ref: str | None = None,
) -> TrajectoryReviewRequest:
    """Create a review request without selecting a scientific method implicitly."""
    if trajectory_file not in receipt.synced_files:
        raise ValueError("trajectory is not locally synced")
    root = workspace_root.resolve()
    local_root = Path(receipt.local_root).resolve()
    if not local_root.is_relative_to(root):
        raise ValueError("collection root is outside the workspace")
    relative = PurePosixPath(trajectory_file)
    if relative.is_absolute() or ".." in relative.parts or "\\" in trajectory_file:
        raise ValueError("trajectory file reference is unsafe")
    trajectory = (local_root / Path(*relative.parts)).resolve()
    if not trajectory.is_relative_to(local_root) or not trajectory.is_file():
        raise ValueError("synced trajectory file is unavailable")
    input_ref = trajectory.relative_to(root).as_posix()
    return TrajectoryReviewRequest(
        request_id=request_id,
        input_ref=input_ref,
        input_format=input_format,
        element_map=element_map,
        checks=checks,
        reference_ref=reference_ref,
        sampling_method=sampling_method,
        sample_count=sample_count,
        seed=seed,
        output_root=output_root,
    )
