"""Deterministic role-to-model policy for Codex logical agents."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import model_validator

from ..config.models import CodexConfig, ModelRoute, ReasoningEffort
from ..contracts.common import NonEmptyStr, StrictContract


class ModelTier(StrEnum):
    ROOT = "root"
    ROUTINE = "routine"
    STANDARD = "standard"
    EXPERT = "expert"
    CRITICAL = "critical"
    REVIEW = "review"


class ScientificRole(StrEnum):
    ROOT_ORCHESTRATION = "root_orchestration"
    TEXT_EXTRACTION = "text_extraction"
    FORMAT_CONVERSION = "format_conversion"
    STATUS_SUMMARY = "status_summary"
    INPUT_GENERATION = "input_generation"
    STRUCTURE_CHECK = "structure_check"
    TASK_ORGANIZATION = "task_organization"
    RESEARCH_PLANNING = "research_planning"
    MODELING_DECISION = "modeling_decision"
    LAMMPS_DESIGN = "lammps_design"
    FAILURE_DIAGNOSIS = "failure_diagnosis"
    CRITICAL_ANALYSIS = "critical_analysis"
    EVIDENCE_CONFLICT = "evidence_conflict"
    NEXT_STEP_DECISION = "next_step_decision"
    REVIEW = "review"

    INTENT_CLARIFICATION = "intent_clarification"
    EVIDENCE_RETRIEVAL = "evidence_retrieval"
    PROGRAM_OPTIMIZATION = "program_optimization"
    RSI_COORDINATION = "rsi_coordination"
    KNOWLEDGE_VERIFICATION = "knowledge_verification"
    INDEPENDENT_EVALUATION = "independent_evaluation"


class Persona(StrEnum):
    INTENT_CLARIFICATION = "intent_clarification"
    EVIDENCE_RETRIEVAL = "evidence_retrieval"
    PEER_1 = "peer-1"
    PEER_2 = "peer-2"
    ADJUDICATOR = "adjudicator"
    ENGINEER = "engineer"
    LEAD = "lead"
    PROGRAM_OPTIMIZATION = "program_optimization"
    RSI_COORDINATION = "rsi_coordination"
    KNOWLEDGE_VERIFICATION = "knowledge_verification"
    INDEPENDENT_EVALUATION = "independent_evaluation"


PERSONA_TIERS = {
    Persona.INTENT_CLARIFICATION: frozenset({ModelTier.STANDARD}),
    Persona.EVIDENCE_RETRIEVAL: frozenset({ModelTier.STANDARD}),
    Persona.PEER_1: frozenset({ModelTier.EXPERT}),
    Persona.PEER_2: frozenset({ModelTier.EXPERT}),
    Persona.ADJUDICATOR: frozenset({ModelTier.REVIEW}),
    Persona.ENGINEER: frozenset({ModelTier.STANDARD, ModelTier.EXPERT}),
    Persona.LEAD: frozenset({ModelTier.CRITICAL}),
    Persona.PROGRAM_OPTIMIZATION: frozenset({ModelTier.EXPERT}),
    Persona.RSI_COORDINATION: frozenset({ModelTier.STANDARD}),
    Persona.KNOWLEDGE_VERIFICATION: frozenset({ModelTier.STANDARD}),
    Persona.INDEPENDENT_EVALUATION: frozenset({ModelTier.REVIEW}),
}


_ROLE_TIER = {
    ScientificRole.ROOT_ORCHESTRATION: ModelTier.ROOT,
    ScientificRole.TEXT_EXTRACTION: ModelTier.ROUTINE,
    ScientificRole.FORMAT_CONVERSION: ModelTier.ROUTINE,
    ScientificRole.STATUS_SUMMARY: ModelTier.ROUTINE,
    ScientificRole.INPUT_GENERATION: ModelTier.STANDARD,
    ScientificRole.STRUCTURE_CHECK: ModelTier.STANDARD,
    ScientificRole.TASK_ORGANIZATION: ModelTier.STANDARD,
    ScientificRole.RESEARCH_PLANNING: ModelTier.EXPERT,
    ScientificRole.MODELING_DECISION: ModelTier.EXPERT,
    ScientificRole.LAMMPS_DESIGN: ModelTier.EXPERT,
    ScientificRole.FAILURE_DIAGNOSIS: ModelTier.EXPERT,
    ScientificRole.CRITICAL_ANALYSIS: ModelTier.CRITICAL,
    ScientificRole.EVIDENCE_CONFLICT: ModelTier.CRITICAL,
    ScientificRole.NEXT_STEP_DECISION: ModelTier.CRITICAL,
    ScientificRole.REVIEW: ModelTier.REVIEW,
}
_NEW_ROLE_TIER = {
    ScientificRole.INTENT_CLARIFICATION: ModelTier.STANDARD,
    ScientificRole.EVIDENCE_RETRIEVAL: ModelTier.STANDARD,
    ScientificRole.PROGRAM_OPTIMIZATION: ModelTier.EXPERT,
    ScientificRole.RSI_COORDINATION: ModelTier.STANDARD,
    ScientificRole.KNOWLEDGE_VERIFICATION: ModelTier.STANDARD,
    ScientificRole.INDEPENDENT_EVALUATION: ModelTier.REVIEW,
}


def task_tier(role: ScientificRole) -> ModelTier:
    return _ROLE_TIER[role] if role in _ROLE_TIER else _NEW_ROLE_TIER[role]


def needs_model_binding(role: ScientificRole) -> bool:
    return role in _NEW_ROLE_TIER


def validate_persona_table() -> None:
    if set(PERSONA_TIERS) != set(Persona) or any(
        not tiers or any(not isinstance(tier, ModelTier) for tier in tiers)
        for tiers in PERSONA_TIERS.values()
    ):
        raise ValueError("incomplete or invalid persona tier mapping")


class ExecutionNode(StrictContract):
    """Frozen system work. StrictContract rejects every model-binding field."""

    execution_kind: Literal["deterministic"]
    node_id: NonEmptyStr
    permissions_ref: NonEmptyStr
    artifact_refs: tuple[NonEmptyStr, ...] = ()


class ModelDelegation(StrictContract):
    persona: Persona
    tier: ModelTier
    role: ScientificRole
    permissions_ref: NonEmptyStr

    @model_validator(mode="after")
    def validate_task_contract(self) -> ModelDelegation:
        if self.tier not in PERSONA_TIERS[self.persona] or self.tier != task_tier(self.role):
            raise ValueError("persona or task incompatible with selected tier")
        if self.role in _NEW_ROLE_TIER and self.persona.value != self.role.value:
            raise ValueError("specialist task requires its registered persona")
        if self.persona.value in _NEW_ROLE_TIER and self.persona.value != self.role.value:
            raise ValueError("specialist persona requires its registered task")
        if (
            self.persona in (Persona.PEER_1, Persona.PEER_2)
            and self.role
            != {
                Persona.PEER_1: ScientificRole.MODELING_DECISION,
                Persona.PEER_2: ScientificRole.RESEARCH_PLANNING,
            }[self.persona]
        ):
            raise ValueError("peer task contract mismatch")
        return self


_ALLOWED_MODELS = {
    "gpt-5.6-luna",
    "gpt-5.6-terra",
    "gpt-5.6-sol",
    "gpt-6-astra",
    "gpt-6.1-sol",
    "gpt-6-sol",
    "gpt-6-luna",
    "gpt-6.2-astra",
    "gpt-6.3-astra",
    "gpt-6.2-sol",
    "claude-opus-5-5",
}


class ResolvedModelRoute(StrictContract):
    role: ScientificRole
    tier: ModelTier
    desired_model: NonEmptyStr
    actual_model: NonEmptyStr | None
    desired_effort: ReasoningEffort
    actual_effort: ReasoningEffort | None
    reason: NonEmptyStr
    fallback: bool = False
    review_independence: Literal[
        "not_applicable", "different_model", "role_separated_only", "unverified"
    ]
    approved_by_policy: bool
    approval_required: bool


class ModelPolicyError(ValueError):
    pass


class CodexModelPolicy:
    def __init__(
        self,
        config: CodexConfig,
        *,
        available_models: set[str] | None = None,
    ) -> None:
        validate_persona_table()
        routes = (config.root, *config.model_policy.values())
        if any(route.model not in _ALLOWED_MODELS for route in routes):
            raise ModelPolicyError("MODEL_NOT_ALLOWED")
        self.config = config
        self.available_models = available_models

    def resolve(
        self,
        role: ScientificRole,
        *,
        requested_model: str | None = None,
        requested_effort: ReasoningEffort | None = None,
        primary_model: str | None = None,
    ) -> ResolvedModelRoute:
        tier = task_tier(role)
        configured = self._configured(tier)
        desired_model = configured.model
        independence: Literal[
            "not_applicable", "different_model", "role_separated_only", "unverified"
        ] = "not_applicable"
        if tier is ModelTier.REVIEW:
            if primary_model == desired_model and configured.alternate_model is not None:
                desired_model = configured.alternate_model
            independence = "unverified"
        proposed_model = requested_model or desired_model
        proposed_effort = requested_effort or configured.reasoning_effort
        changed = (
            proposed_model != desired_model or proposed_effort is not configured.reasoning_effort
        )
        unavailable = (
            self.available_models is not None and proposed_model not in self.available_models
        )
        if unavailable:
            return ResolvedModelRoute(
                role=role,
                tier=tier,
                desired_model=proposed_model,
                actual_model=None,
                desired_effort=proposed_effort,
                actual_effort=None,
                reason="CONFIGURED_MODEL_UNAVAILABLE",
                review_independence=independence,
                approved_by_policy=False,
                approval_required=True,
            )
        return ResolvedModelRoute(
            role=role,
            tier=tier,
            desired_model=proposed_model,
            actual_model=None,
            desired_effort=proposed_effort,
            actual_effort=None,
            reason="OVERRIDE_PROPOSED" if changed else "CONFIGURED_POLICY",
            fallback=changed,
            review_independence=independence,
            approved_by_policy=not changed,
            approval_required=changed,
        )

    def resolve_delegation(
        self,
        delegation: ModelDelegation,
        *,
        requested_model: str | None = None,
        requested_effort: ReasoningEffort | None = None,
        primary_model: str | None = None,
    ) -> ResolvedModelRoute:
        validated = ModelDelegation.model_validate(delegation.model_dump())
        return self.resolve(
            validated.role,
            requested_model=requested_model,
            requested_effort=requested_effort,
            primary_model=primary_model,
        )

    def _configured(self, tier: ModelTier) -> ModelRoute:
        if tier is ModelTier.ROOT:
            return self.config.root
        return self.config.model_policy[tier.value]
