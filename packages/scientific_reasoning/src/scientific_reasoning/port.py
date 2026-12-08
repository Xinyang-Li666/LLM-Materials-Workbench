"""Vendor-neutral scientific knowledge and reasoning port."""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol, runtime_checkable

from .models import (
    EvidenceRef,
    KnowledgeScope,
    ReasoningRequest,
    ReasoningResult,
    StrictContract,
    ToolError,
)


class KnowledgeHealthStatus(StrEnum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


class KnowledgeHealthResult(StrictContract):
    """Health information returned by a knowledge implementation."""

    status: KnowledgeHealthStatus
    metrics: dict[str, str | int | float | bool | None]
    tool_errors: tuple[ToolError, ...] = ()


@runtime_checkable
class ScientificReasoningPort(Protocol):
    def search(self, query: str, scope: KnowledgeScope) -> tuple[EvidenceRef, ...]: ...

    def reason(self, request: ReasoningRequest) -> ReasoningResult: ...

    def health(self, scope: KnowledgeScope) -> KnowledgeHealthResult: ...
