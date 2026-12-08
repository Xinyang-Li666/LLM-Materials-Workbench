"""Input integrity checks shared by scientific analyzers."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import Field, field_validator

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from .models import (
    AnalysisRequest,
    GateStatus,
    QualityGateResult,
    TerminalStatus,
)
from .units import convert_quantity


class ArtifactInspection(StrictContract):
    artifact_ref: NonEmptyStr
    observed_hash: Sha256Hex
    frame_times: tuple[float, ...]
    time_unit: Literal["fs", "ps", "ns"]
    expected_frame_count: Annotated[int, Field(ge=1)]
    truncated: bool

    @field_validator("frame_times")
    @classmethod
    def require_finite_times(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        if any(not math.isfinite(value) for value in values):
            raise ValueError("frame times must be finite")
        return values


def validate_input_integrity(
    request: AnalysisRequest,
    inspections: tuple[ArtifactInspection, ...],
) -> QualityGateResult:
    """Validate immutable artifacts and time axes without fabricating data."""
    failure_codes: set[str] = set()
    inspected = {item.artifact_ref: item for item in inspections}
    if len(inspected) != len(inspections):
        failure_codes.add("DUPLICATE_ARTIFACT_INSPECTION")
    requested = set(request.artifact_refs)
    inconclusive_codes = {"MISSING_ARTIFACT"} if requested - set(inspected) else set()
    if set(inspected) - requested:
        failure_codes.add("UNEXPECTED_ARTIFACT")

    total_frames = 0
    for reference in sorted(requested & set(inspected)):
        item = inspected[reference]
        if item.observed_hash != request.artifact_hashes[reference]:
            failure_codes.add("ARTIFACT_HASH_MISMATCH")
        if item.truncated:
            inconclusive_codes.add("TRUNCATED_ARTIFACT")
        if len(item.frame_times) < item.expected_frame_count:
            inconclusive_codes.add("MISSING_FRAMES")
        standard_times = [
            convert_quantity(value, unit=item.time_unit, dimension="time").standard_value
            for value in item.frame_times
        ]
        if any(
            right <= left
            for left, right in zip(standard_times, standard_times[1:], strict=False)
        ):
            failure_codes.add("NON_MONOTONIC_TIME_AXIS")
        total_frames += len(item.frame_times)

    evidence_refs = tuple(item.artifact_ref for item in inspections)
    if failure_codes:
        return QualityGateResult(
            gate_id="input-integrity-v1",
            gate_name="analysis input integrity",
            status=GateStatus.FAILED,
            metrics={},
            thresholds={"strictly_monotonic_time": True},
            evidence_refs=evidence_refs,
            failure_codes=tuple(sorted(failure_codes | inconclusive_codes)),
            recommended_terminal_status=TerminalStatus.FAILED_WITH_DIAGNOSIS,
        )
    if inconclusive_codes:
        return QualityGateResult(
            gate_id="input-integrity-v1",
            gate_name="analysis input integrity",
            status=GateStatus.INCONCLUSIVE,
            metrics={},
            thresholds={"strictly_monotonic_time": True},
            evidence_refs=evidence_refs,
            failure_codes=tuple(sorted(inconclusive_codes)),
            recommended_terminal_status=TerminalStatus.INCONCLUSIVE,
        )
    return QualityGateResult(
        gate_id="input-integrity-v1",
        gate_name="analysis input integrity",
        status=GateStatus.PASSED,
        metrics={"artifact_count": len(inspections), "frame_count": total_frames},
        thresholds={"strictly_monotonic_time": True},
        evidence_refs=evidence_refs,
        failure_codes=(),
    )
