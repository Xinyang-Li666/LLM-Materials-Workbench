"""Small scientific discussion contracts; execution authorization stays in workflow."""

from typing import Any, Literal

from pydantic import Field

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract


class ScientificProposal(StrictContract):
    proposal: NonEmptyStr
    participant: str | None = None
    question_hash: str | None = None
    evidence_hash: str | None = None
    candidate_routes: tuple[str, ...] = ()
    mechanism: str | None = None
    supporting_evidence: tuple[str, ...] = ()
    competing_explanations: tuple[str, ...] = ()
    discriminating_next_steps: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()


class ResearchSynthesis(StrictContract):
    decision: NonEmptyStr
    rationale: NonEmptyStr
    disagreements: list[str] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)
    adopted: list[str] = Field(default_factory=list)
    not_adopted: list[str] = Field(default_factory=list)
    decision_status: Literal["can_advance", "needs_evidence", "budget_paused"] = "needs_evidence"
    evidence_hash: NonEmptyStr
    participant_outputs: dict[str, str]
    different_models: bool
    production_verified: bool
    compute_authorized: Literal[False] = False


class HostInvocationEvidence(StrictContract):
    actual_host_id: NonEmptyStr | None = Field(default=None, exclude_if=lambda v: v is None)
    host_identity_sha256: Sha256Hex | None = Field(default=None, exclude_if=lambda v: v is None)
    project_id: NonEmptyStr
    discussion_id: NonEmptyStr
    evidence_hash: NonEmptyStr
    dispatch_id: NonEmptyStr
    task_id: NonEmptyStr
    host_agent_id: NonEmptyStr
    host_invocation_id: NonEmptyStr
    requested_model: NonEmptyStr
    requested_effort: NonEmptyStr
    actual_model: NonEmptyStr
    actual_effort: NonEmptyStr
    identity_source_ref: NonEmptyStr
    expected_contract: NonEmptyStr
    output_hash: NonEmptyStr
    simulated: bool = False


class ResearchSubset(StrictContract):
    run_id: NonEmptyStr
    algorithm_version: Literal[1] = 1
    models: tuple[NonEmptyStr, NonEmptyStr]


class DiscussionPacket(StrictContract):
    subset: ResearchSubset | None = Field(default=None, exclude_if=lambda v: v is None)
    project_id: NonEmptyStr
    discussion_id: NonEmptyStr
    question: NonEmptyStr
    trigger: NonEmptyStr
    evidence: dict[str, str]
    evidence_hash: NonEmptyStr
    policy_hash: NonEmptyStr
    max_calls: int = Field(ge=2)
    dispatches: list[dict[str, Any]]
    synthesis: ResearchSynthesis | None = None
    simulated: bool = False
    budget_authorization: dict[str, Any] | None = None
    budget_history: list[dict[str, Any]] = Field(default_factory=list)
