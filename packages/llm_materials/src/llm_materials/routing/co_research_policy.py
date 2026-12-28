"""Versioned, explicitly bound co-research policy; never evidence of an invocation."""

from hashlib import sha256
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, model_validator

from ..config.models import ReasoningEffort
from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from ..workflow.approval import content_hash
from .codex_policy import _ALLOWED_MODELS, ModelDelegation, Persona

V1_MODELS = {
    "gpt-6.1-sol": ("medium", "high"),
    "gpt-6-astra": ("low", "medium", "high"),
    "gpt-6-sol": ("medium", "high"),
    "gpt-6-luna": ("medium", "high"),
}
V2_MODELS = {
    **V1_MODELS,
    "gpt-6.2-astra": ("medium", "high", "xhigh"),
    "gpt-6.2-sol": ("low", "medium", "high", "xhigh"),
    "claude-opus-5-5": ("medium", "high"),
}
V1_POOL = ("gpt-6.1-sol", "gpt-6-astra", "gpt-6-sol")
V2_POOL = (*V1_POOL, "gpt-6.2-astra", "gpt-6.2-sol")
# Explicit opt-ins preserve the defaults and hashes of existing v2 policies.
V2_SUPPORTED_MODELS = {**V2_MODELS, "gpt-6.3-astra": ("high",)}


V2_EXPLICIT_EFFORTS = {**V2_SUPPORTED_MODELS, "gpt-6.3-astra": ("medium", "high")}


class CliBinding(StrictContract):
    """A registered CLI/package identity verified for this model, effort and read-only mode."""

    model: NonEmptyStr
    host_id: NonEmptyStr
    host_identity_sha256: Sha256Hex
    channel: Literal["codex", "codex-native", "claude"]
    cli_version: NonEmptyStr
    executable_sha256: Sha256Hex
    effort: ReasoningEffort
    verification_ref: NonEmptyStr
    endpoint: str | None = Field(default=None, exclude_if=lambda value: value is None)

    def matches_effort(self, actual, requested, evidence=None):
        if evidence == "request_only":
            return self.channel == "claude" and actual is None and requested == self.effort
        return evidence is None and actual == self.effort

    @model_validator(mode="after")
    def valid_channel(self) -> "CliBinding":
        if self.endpoint is not None:
            origin = urlsplit(self.endpoint)
            if (self.channel != "claude" or origin.scheme != "https" or not origin.hostname
                    or origin.username is not None or origin.password is not None
                    or origin.path or origin.query or origin.fragment):
                raise ValueError("expected a Claude HTTPS origin")
        expected = {"claude"} if self.model == "claude-opus-5-5" else {"codex", "codex-native"}
        if self.model not in _ALLOWED_MODELS or self.channel not in expected:
            raise ValueError("model or CLI channel not allowed")
        return self


class ProducerIdentity(StrictContract):
    """Actual identity from a bound producer receipt, keyed by the artifact under review."""

    artifact_ref: NonEmptyStr
    actual_model: NonEmptyStr
    actual_host_id: NonEmptyStr
    host_identity_sha256: Sha256Hex
    receipt_ref: NonEmptyStr


class FrozenModelBinding(StrictContract):
    delegation: ModelDelegation
    policy_hash: Sha256Hex
    cli: CliBinding
    reviewed: tuple[ProducerIdentity, ...] = ()

    def require_independent(
        self, model: str | None, host_id: str | None, identity_digest: str | None
    ) -> None:
        if self.delegation.persona != Persona.INDEPENDENT_EVALUATION:
            return
        if (
            not model
            or not host_id
            or not identity_digest
            or not self.reviewed
            or any(
                model == author.actual_model
                or host_id == author.actual_host_id
                or identity_digest == author.host_identity_sha256
                or author.actual_model not in _ALLOWED_MODELS
                for author in self.reviewed
            )
        ):
            raise ValueError("INDEPENDENCE_UNVERIFIED")

    @model_validator(mode="after")
    def independent_candidate(self) -> "FrozenModelBinding":
        self.require_independent(self.cli.model, self.cli.host_id, self.cli.host_identity_sha256)
        return self


class CoResearchPolicy(StrictContract):
    policy_version: int = Field(default=1, ge=1, le=2)
    role_models: dict[str, tuple[str, ...]] = Field(default_factory=lambda: V1_MODELS.copy())
    research_pool: tuple[str, ...] = V1_POOL
    cli_bindings: tuple[CliBinding, ...] = Field(default=(), exclude_if=lambda value: not value)
    default_max_research_calls: int = Field(default=4, ge=2, le=4)
    triggers: tuple[str, ...] = (
        "research_plan",
        "next_direction",
        "scientific_conflict",
        "core_conclusion",
    )
    suggested_pair: tuple[str, str] = ("gpt-6.1-sol", "gpt-6-astra")
    context_budget_chars: int = Field(default=24000, ge=1000, le=200000)

    @model_validator(mode="before")
    @classmethod
    def version_defaults(cls, raw):
        if isinstance(raw, dict) and raw.get("policy_version") == 2:
            return {"role_models": V2_MODELS, "research_pool": V2_POOL, **raw}
        return raw

    @model_validator(mode="after")
    def validate_pool(self) -> "CoResearchPolicy":
        if (
            len(set(self.research_pool)) < 2
            or "gpt-6-luna" in self.research_pool
            or not set(self.research_pool).issubset(self.role_models)
        ):
            raise ValueError("research pool needs two supported non-routine models")
        if len(set(self.suggested_pair)) != 2 or not set(self.suggested_pair).issubset(
            self.research_pool
        ):
            raise ValueError("suggested pair must use two different research models")
        if self.policy_version == 2:
            if not set(self.role_models) <= _ALLOWED_MODELS or any(
                not efforts
                or not set(efforts) <= set(V2_EXPLICIT_EFFORTS.get(model, ("low", "medium", "high")))
                for model, efforts in self.role_models.items()
            ):
                raise ValueError("invalid version 2 models or efforts")
            seen = set()
            hosts = {}
            for cli in self.cli_bindings:
                key = (cli.model, cli.host_id, cli.effort)
                identity = (
                    cli.host_identity_sha256,
                    cli.channel,
                    cli.cli_version,
                    cli.executable_sha256,
                    cli.endpoint,
                )
                if cli.effort not in self.role_models.get(cli.model, ()) or key in seen:
                    raise ValueError("unapproved or duplicate CLI triple")
                if hosts.setdefault(cli.host_id, identity) != identity:
                    raise ValueError("inconsistent CLI host identity")
                seen.add(key)
        elif self.cli_bindings:
            raise ValueError("CLI bindings require policy v2")
        elif any(
            not efforts or not set(efforts).issubset({"low", "medium", "high"})
            for efforts in self.role_models.values()
        ):
            raise ValueError("invalid pool reasoning efforts")
        return self

    @property
    def content_hash(self) -> str:
        return content_hash(self.model_dump(mode="json"))

    def require_selection(
        self, role: Literal["research", "engineer", "root"], model: str, effort: str
    ) -> None:
        if model not in self.role_models or effort not in self.role_models[model]:
            raise ValueError("MODEL_OR_EFFORT_OUTSIDE_APPROVED_POOL")
        if role not in ("research", "engineer", "root"):
            raise ValueError("unknown selection role")
        if role == "research" and model not in self.research_pool:
            raise ValueError("MODEL_OUTSIDE_RESEARCH_POOL")

    def require_binding(self, binding: FrozenModelBinding) -> None:
        if binding.policy_hash != self.content_hash or binding.cli not in self.cli_bindings:
            raise ValueError("CLI_TRIPLE_UNAVAILABLE")
        if binding.delegation.persona == Persona.INTENT_CLARIFICATION:
            raise ValueError("liaison requires a separately verified communication binding")
        kind = {
            Persona.PEER_1: "research",
            Persona.PEER_2: "research",
            Persona.ENGINEER: "engineer",
            Persona.PROGRAM_OPTIMIZATION: "engineer",
        }.get(binding.delegation.persona, "root")
        self.require_selection(kind, binding.cli.model, binding.cli.effort)

    def select_pair(self, effort: ReasoningEffort, *, run_id: str | None = None) -> tuple[str, str]:
        eligible = sorted(
            {
                cli.model
                for cli in self.cli_bindings
                if cli.effort == effort and cli.model in self.research_pool
            },
            key=str.encode,
        )
        if run_id is None:
            if not set(self.suggested_pair) <= set(eligible):
                raise ValueError("default research pair unavailable")
            return self.suggested_pair
        if not run_id.strip() or len(eligible) < 2:
            raise ValueError("run subset needs two eligible models")
        index = int.from_bytes(sha256(run_id.encode()).digest(), "big") % len(eligible)
        return eligible[index], eligible[(index + 1) % len(eligible)]
