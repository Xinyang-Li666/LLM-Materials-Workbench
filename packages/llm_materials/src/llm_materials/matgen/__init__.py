"""Typed adapter boundary for the pinned LLM-MatGen release."""

from .capabilities import detect_capabilities
from .collection_bridge import trajectory_request_from_receipt
from .models import (
    ArtifactManifest,
    MatGenCapabilities,
    StructureRequest,
    TrajectoryReviewRequest,
)

__all__ = [
    "ArtifactManifest",
    "MatGenCapabilities",
    "StructureRequest",
    "TrajectoryReviewRequest",
    "detect_capabilities",
    "trajectory_request_from_receipt",
]
