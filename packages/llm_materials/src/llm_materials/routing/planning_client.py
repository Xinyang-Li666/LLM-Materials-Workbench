"""Frozen Codex planning output for existing injectable planners, without an API fallback."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from ..workflow.approval import content_hash


class FrozenPlanningArtifact(StrictContract):
    project_id: NonEmptyStr
    evidence_hash: Sha256Hex
    input_hash: Sha256Hex
    task_schema_ref: Sha256Hex
    output: NonEmptyStr
    output_hash: Sha256Hex
    discussion_ref: NonEmptyStr


def validate_planning_artifact(
    artifact: FrozenPlanningArtifact,
    *,
    project_id: str,
    evidence_hash: str,
    input_hash: str,
    task_schema_ref: str,
    quotas: dict[str, int],
    parser: Callable[[str], Any],
    batch_validator: Callable[[Any, dict[str, int]], Any],
) -> Any:
    """Validate provenance first, then call the external project's original science schema."""
    if (
        artifact.project_id,
        artifact.evidence_hash,
        artifact.input_hash,
        artifact.task_schema_ref,
    ) != (project_id, evidence_hash, input_hash, task_schema_ref) or content_hash(
        artifact.output
    ) != artifact.output_hash:
        raise ValueError("planning artifact source/input/schema/output version mismatch")
    return batch_validator(parser(artifact.output), quotas)


class CodexPlanningArtifactClient:
    """Implements LLMPlanner's existing (prompt, schema) -> raw JSON callable."""

    def __init__(self, path: Path, *, project_id: str, evidence_hash: str):
        self.path, self.project_id, self.evidence_hash = Path(path), project_id, evidence_hash

    def __call__(self, prompt: str, schema: dict[str, Any]) -> str:
        artifact = FrozenPlanningArtifact.model_validate_json(self.path.read_text(encoding="utf-8"))
        if (
            artifact.project_id,
            artifact.evidence_hash,
            artifact.input_hash,
            artifact.task_schema_ref,
        ) != (
            self.project_id,
            self.evidence_hash,
            content_hash(json.loads(prompt)),
            content_hash(schema),
        ) or content_hash(artifact.output) != artifact.output_hash:
            raise ValueError(
                "Codex planning artifact version mismatch; regenerate from current input"
            )
        # The caller's existing LLMPlanner invokes parse_json_tasks and validate_task_batch.
        return artifact.output
