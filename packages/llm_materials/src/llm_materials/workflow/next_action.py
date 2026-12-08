"""Bounded scientific next-action proposals and deterministic evaluation."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import Field, model_validator

from ..contracts.common import NonEmptyStr, StrictContract
from ..contracts.decision import ApprovalState, DecisionRecord, ParameterChange, ResourceCost
from ..contracts.research import AutonomyLevel
from .authorization import ActionAuthorizer, AuthorizationError, classify_action


class ProposalStatus(StrEnum):
    AUTHORIZED = "authorized"
    USER_DECISION_REQUIRED = "user_decision_required"
    BLOCKED = "blocked"
    STOPPED = "stopped"


class NextActionProposal(StrictContract):
    proposal_id: NonEmptyStr
    project_id: NonEmptyStr
    facts: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    unresolved_question: NonEmptyStr
    candidate_explanations: Annotated[tuple[NonEmptyStr, ...], Field(min_length=2)]
    discriminating_action: NonEmptyStr
    information_gain: Annotated[float, Field(ge=0, le=1)]
    parameter_diff: dict[NonEmptyStr, ParameterChange]
    estimated_cost: ResourceCost
    permission_level: AutonomyLevel
    stop_conditions: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    evidence_refs: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    max_repetitions: Annotated[int, Field(ge=1)]

    @model_validator(mode="after")
    def require_deterministic_permission(self) -> NextActionProposal:
        try:
            required = classify_action(self.discriminating_action)
        except AuthorizationError as exc:
            raise ValueError(str(exc)) from exc
        if self.permission_level is not required:
            raise ValueError("declared permission does not match action classification")
        return self


class ProposalResult(StrictContract):
    proposal_id: NonEmptyStr
    status: ProposalStatus
    decision: DecisionRecord
    reason_code: NonEmptyStr | None
    reason_detail: NonEmptyStr | None

    @model_validator(mode="after")
    def require_reason_for_non_authorized_status(self) -> ProposalResult:
        needs_reason = self.status is not ProposalStatus.AUTHORIZED
        if needs_reason != (self.reason_code is not None):
            raise ValueError("proposal result reason is inconsistent with status")
        return self


class NextActionEvaluator:
    """Convert proposals to existing decisions and enforce contract boundaries."""

    def __init__(self, authorizer: ActionAuthorizer) -> None:
        self._authorizer = authorizer

    def evaluate(
        self,
        proposal: NextActionProposal,
        *,
        prior_ineffective_attempts: int,
        expected_budget_revision: int,
    ) -> ProposalResult:
        if prior_ineffective_attempts < 0:
            raise ValueError("prior ineffective attempts cannot be negative")
        decision = self._to_decision(proposal)
        if prior_ineffective_attempts >= proposal.max_repetitions:
            return ProposalResult(
                proposal_id=proposal.proposal_id,
                status=ProposalStatus.STOPPED,
                decision=decision,
                reason_code="REPEATED_ACTION_LIMIT",
                reason_detail="The approved repeated-action limit has been reached.",
            )
        if proposal.permission_level is AutonomyLevel.L3:
            return ProposalResult(
                proposal_id=proposal.proposal_id,
                status=ProposalStatus.USER_DECISION_REQUIRED,
                decision=decision,
                reason_code="L3_USER_APPROVAL_REQUIRED",
                reason_detail="Scientific scope or method changes require a user decision.",
            )
        try:
            self._authorizer.authorize(
                proposal.project_id,
                decision,
                expected_budget_revision=expected_budget_revision,
            )
        except AuthorizationError as exc:
            return ProposalResult(
                proposal_id=proposal.proposal_id,
                status=ProposalStatus.BLOCKED,
                decision=decision,
                reason_code="CONTRACT_OR_BUDGET_BLOCKED",
                reason_detail=str(exc),
            )
        return ProposalResult(
            proposal_id=proposal.proposal_id,
            status=ProposalStatus.AUTHORIZED,
            decision=decision,
            reason_code=None,
            reason_detail=None,
        )

    @staticmethod
    def _to_decision(proposal: NextActionProposal) -> DecisionRecord:
        approval_state = (
            ApprovalState.PROPOSED
            if proposal.permission_level is AutonomyLevel.L3
            else ApprovalState.NOT_REQUIRED
        )
        return DecisionRecord(
            decision_id=proposal.proposal_id,
            project_id=proposal.project_id,
            trigger=proposal.unresolved_question,
            evidence_refs=list(proposal.evidence_refs),
            candidates=[proposal.discriminating_action, "stop_and_report_unresolved"],
            selected_action=proposal.discriminating_action,
            parameter_diff=proposal.parameter_diff,
            estimated_cost=proposal.estimated_cost,
            permission_level=proposal.permission_level,
            approval_state=approval_state,
            stop_conditions=list(proposal.stop_conditions),
        )
