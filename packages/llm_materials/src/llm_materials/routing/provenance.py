"""Safe conversion of resolved routes into report-visible model provenance."""

from __future__ import annotations

from ..workflow.views import ModelSourceSummary
from .co_research import HostInvocationEvidence
from .codex_policy import ResolvedModelRoute


def model_source_from_route(
    route: ResolvedModelRoute,
    *,
    dispatch_id: str | None = None,
    invocation_id: str | None = None,
) -> ModelSourceSummary:
    # A route, even a legacy route with populated actual fields, is not a host receipt.
    return ModelSourceSummary(
        model_id="unknown",
        role=route.role.value,
        route_reason=route.reason,
        reported_model_id=None,
        review_independence="unverified",
        desired_model=route.desired_model,
        actual_model=None,
        desired_effort=route.desired_effort.value,
        actual_effort=None,
        fallback=route.fallback,
        invocation_id=invocation_id,
        dispatch_id=dispatch_id,
    )


def model_source_from_verified_host(evidence: HostInvocationEvidence) -> ModelSourceSummary:
    """For evidence already accepted by the trusted host bridge, never a proposed route."""
    if evidence.simulated:
        raise ValueError("simulated host identity is not a production model source")
    return ModelSourceSummary(
        model_id=evidence.actual_model,
        role="research_planning",
        route_reason="VERIFIED_CODEX_HOST_EVIDENCE",
        review_independence="not_applicable",
        desired_model=evidence.requested_model,
        actual_model=evidence.actual_model,
        desired_effort=evidence.requested_effort,
        actual_effort=evidence.actual_effort,
        invocation_id=evidence.host_invocation_id,
        dispatch_id=evidence.dispatch_id,
    )
