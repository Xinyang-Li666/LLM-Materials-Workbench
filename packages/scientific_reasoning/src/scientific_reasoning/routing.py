"""Rule-based, vendor-neutral model routing and independent review."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Protocol

from pydantic import Field, JsonValue, model_validator

from .models import NonEmptyStr, PermissionLevel, StrictContract


class ModelTier(StrEnum):
    LOW_COST = "low_cost"
    STRONG = "strong"


class ScientificTask(StrEnum):
    EXTRACTION = "extraction"
    FORMATTING = "formatting"
    STATUS_EXPLANATION = "status_explanation"
    TEMPLATE_FILL = "template_fill"
    PLANNING = "planning"
    SCRIPT_AUTHORING = "script_authoring"
    ANOMALY_EXPLANATION = "anomaly_explanation"
    SCIENTIFIC_INTERPRETATION = "scientific_interpretation"
    PUBLICATION_CONCLUSION = "publication_conclusion"


class RoutingStatus(StrEnum):
    COMPLETED = "completed"
    PAUSED = "paused"


class ReviewIndependence(StrEnum):
    NOT_REVIEWED = "not_reviewed"
    SAME_MODEL = "same_model"
    INDEPENDENT = "independent"


class CostSource(StrEnum):
    UNKNOWN = "unknown"
    CONFIGURED_CATALOG = "configured_catalog"
    PROVIDER_REPORTED = "provider_reported"


class ModelUnavailableError(RuntimeError):
    """Raised by an LLM client when a requested model cannot be used."""


class ModelProfile(StrictContract):
    model_id: NonEmptyStr
    tier: ModelTier
    available: bool


class RoleConfig(StrictContract):
    role: NonEmptyStr
    low_cost_model: NonEmptyStr
    strong_model: NonEmptyStr
    reviewer_model: NonEmptyStr


class RoutingRequest(StrictContract):
    request_id: NonEmptyStr
    task: ScientificTask
    role: NonEmptyStr
    prompt: NonEmptyStr
    contract_ref: NonEmptyStr
    evidence_refs: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    permission_level: PermissionLevel
    output_schema: dict[str, JsonValue] | None = None
    escalation_signals: tuple[NonEmptyStr, ...] = ()
    require_review: bool = False
    require_independent_review: bool = False


class ModelInvocation(StrictContract):
    request_id: NonEmptyStr
    model_id: NonEmptyStr
    role: NonEmptyStr
    task: ScientificTask
    prompt: NonEmptyStr
    contract_ref: NonEmptyStr
    evidence_refs: tuple[NonEmptyStr, ...]
    permission_level: PermissionLevel
    correction_number: int = Field(ge=0, le=1)
    review_mode: bool
    output_schema: dict[str, JsonValue] | None = None


class LLMOutput(StrictContract):
    content: NonEmptyStr
    model_version: NonEmptyStr | None
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float | None = Field(default=None, ge=0)
    cost_source: CostSource = CostSource.UNKNOWN
    provider_request_id: NonEmptyStr | None = None
    reported_model_id: NonEmptyStr | None = None
    cached_tokens: int = Field(default=0, ge=0)
    latency_ms: int = Field(default=0, ge=0)
    finish_reason: NonEmptyStr | None = None
    attempt_count: int = Field(default=1, ge=1)


class OutputValidation(StrictContract):
    valid: bool
    failure_codes: tuple[NonEmptyStr, ...]

    @model_validator(mode="after")
    def require_consistent_validation(self) -> OutputValidation:
        if self.valid == bool(self.failure_codes):
            raise ValueError("validation decision and failure codes are inconsistent")
        return self


class ModelCallRecord(StrictContract):
    model_id: NonEmptyStr
    model_version: NonEmptyStr | None
    tier: ModelTier
    role: NonEmptyStr
    route_reason: NonEmptyStr
    escalation_reason: NonEmptyStr | None
    correction_count: int = Field(ge=0, le=1)
    review_mode: bool
    validation: OutputValidation
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float | None = Field(default=None, ge=0)
    cost_source: CostSource = CostSource.UNKNOWN
    provider_request_id: NonEmptyStr | None = None
    reported_model_id: NonEmptyStr | None = None
    cached_tokens: int = Field(default=0, ge=0)
    latency_ms: int = Field(default=0, ge=0)
    finish_reason: NonEmptyStr | None = None
    attempt_count: int = Field(default=1, ge=1)


class RoutingResult(StrictContract):
    request_id: NonEmptyStr
    status: RoutingStatus
    permission_level: PermissionLevel
    primary_output: str | None
    review_output: str | None
    records: tuple[ModelCallRecord, ...]
    pause_reason: str | None
    review_independence: ReviewIndependence = ReviewIndependence.NOT_REVIEWED

    @model_validator(mode="after")
    def require_status_consistency(self) -> RoutingResult:
        if self.status is RoutingStatus.PAUSED and self.pause_reason is None:
            raise ValueError("paused routing result requires a reason")
        if self.status is RoutingStatus.COMPLETED and self.primary_output is None:
            raise ValueError("completed routing result requires primary output")
        return self


class LLMClient(Protocol):
    def complete(self, invocation: ModelInvocation) -> LLMOutput: ...


class OutputValidator(Protocol):
    def validate(self, task: ScientificTask, output: LLMOutput) -> OutputValidation: ...


_ROUTINE_TASKS = {
    ScientificTask.EXTRACTION,
    ScientificTask.FORMATTING,
    ScientificTask.STATUS_EXPLANATION,
    ScientificTask.TEMPLATE_FILL,
}


class ModelRouter:
    """Route by explicit scientific-risk rules, never by model self-confidence."""

    def __init__(
        self,
        profiles: tuple[ModelProfile, ...],
        role_config: RoleConfig,
        client: LLMClient,
        validator: OutputValidator,
    ) -> None:
        self._profiles = {item.model_id: item for item in profiles}
        self._config = role_config
        self._client = client
        self._validator = validator
        for model_id in (
            role_config.low_cost_model,
            role_config.strong_model,
            role_config.reviewer_model,
        ):
            if model_id not in self._profiles:
                raise ValueError(f"role configuration references unknown model: {model_id}")
        expected_tiers = {
            role_config.strong_model: ModelTier.STRONG,
            role_config.reviewer_model: ModelTier.STRONG,
        }
        for model_id, expected in expected_tiers.items():
            if self._profiles[model_id].tier is not expected:
                raise ValueError(f"model tier mismatch for {model_id}: expected {expected}")

    def run(self, request: RoutingRequest) -> RoutingResult:
        if request.role != self._config.role:
            raise ValueError("request role does not match router role configuration")

        records: list[ModelCallRecord] = []
        direct_escalation = bool(request.escalation_signals)
        routine = request.task in _ROUTINE_TASKS and not direct_escalation
        if routine:
            primary, pause_reason = self._run_low_cost(request, records)
        else:
            reason = "DIRECT_ESCALATION" if direct_escalation else "HIGH_RISK_TASK"
            escalation = ",".join(request.escalation_signals) or None
            primary, pause_reason = self._run_strong(
                request,
                records,
                route_reason=reason,
                escalation_reason=escalation,
            )

        if pause_reason is not None:
            return self._paused(request, records, pause_reason)
        assert primary is not None

        review_output: str | None = None
        automatic_independent_review = (
            request.task is ScientificTask.PUBLICATION_CONCLUSION
            or "EVIDENCE_CONFLICT" in request.escalation_signals
        )
        review_required = (
            request.require_review
            or request.require_independent_review
            or automatic_independent_review
        )
        independent_required = (
            request.require_independent_review or automatic_independent_review
        )
        review_independence = ReviewIndependence.NOT_REVIEWED
        if review_required:
            if (
                independent_required
                and self._config.reviewer_model == self._config.strong_model
            ):
                return self._paused(
                    request,
                    records,
                    "INDEPENDENT_REVIEW_MODEL_REQUIRED",
                    primary,
                )
            review_output, pause_reason = self._run_review(request, records)
            if pause_reason is not None:
                return self._paused(request, records, pause_reason, primary)
            review_independence = (
                ReviewIndependence.INDEPENDENT
                if self._config.reviewer_model != self._config.strong_model
                else ReviewIndependence.SAME_MODEL
            )

        return RoutingResult(
            request_id=request.request_id,
            status=RoutingStatus.COMPLETED,
            permission_level=request.permission_level,
            primary_output=primary,
            review_output=review_output,
            records=tuple(records),
            pause_reason=None,
            review_independence=review_independence,
        )

    def _run_low_cost(
        self, request: RoutingRequest, records: list[ModelCallRecord]
    ) -> tuple[str | None, str | None]:
        for correction in (0, 1):
            outcome = self._invoke(
                request,
                model_id=self._config.low_cost_model,
                correction=correction,
                review_mode=False,
                route_reason="ROUTINE_TASK",
                escalation_reason=None,
                records=records,
            )
            if outcome is None:
                break
            output, validation = outcome
            if validation.valid:
                return output.content, None

        failure_codes = records[-1].validation.failure_codes if records else ()
        return self._run_strong(
            request,
            records,
            route_reason="LOW_COST_VALIDATION_FAILED",
            escalation_reason=",".join(failure_codes) or "LOW_COST_MODEL_UNAVAILABLE",
        )

    def _run_strong(
        self,
        request: RoutingRequest,
        records: list[ModelCallRecord],
        *,
        route_reason: str,
        escalation_reason: str | None,
    ) -> tuple[str | None, str | None]:
        outcome = self._invoke(
            request,
            model_id=self._config.strong_model,
            correction=0,
            review_mode=False,
            route_reason=route_reason,
            escalation_reason=escalation_reason,
            records=records,
        )
        if outcome is None:
            return None, "STRONG_MODEL_UNAVAILABLE"
        output, validation = outcome
        if not validation.valid:
            return None, "STRONG_MODEL_VALIDATION_FAILED"
        return output.content, None

    def _run_review(
        self, request: RoutingRequest, records: list[ModelCallRecord]
    ) -> tuple[str | None, str | None]:
        independent = self._config.reviewer_model != self._config.strong_model
        outcome = self._invoke(
            request,
            model_id=self._config.reviewer_model,
            correction=0,
            review_mode=True,
            route_reason="INDEPENDENT_REVIEW" if independent else "SAME_MODEL_REVIEW",
            escalation_reason=None,
            records=records,
        )
        if outcome is None:
            return None, "REVIEW_MODEL_UNAVAILABLE"
        output, validation = outcome
        if not validation.valid:
            return None, "INDEPENDENT_REVIEW_VALIDATION_FAILED"
        return output.content, None

    def _invoke(
        self,
        request: RoutingRequest,
        *,
        model_id: str,
        correction: int,
        review_mode: bool,
        route_reason: str,
        escalation_reason: str | None,
        records: list[ModelCallRecord],
    ) -> tuple[LLMOutput, OutputValidation] | None:
        profile = self._profiles[model_id]
        if not profile.available:
            return None
        invocation = ModelInvocation(
            request_id=request.request_id,
            model_id=model_id,
            role=request.role,
            task=request.task,
            prompt=request.prompt,
            contract_ref=request.contract_ref,
            evidence_refs=request.evidence_refs,
            permission_level=request.permission_level,
            correction_number=correction,
            review_mode=review_mode,
            output_schema=request.output_schema,
        )
        try:
            output = self._client.complete(invocation)
        except ModelUnavailableError:
            return None
        validation = self._validator.validate(request.task, output)
        records.append(
            ModelCallRecord(
                model_id=model_id,
                model_version=output.model_version,
                tier=profile.tier,
                role=request.role,
                route_reason=route_reason,
                escalation_reason=escalation_reason,
                correction_count=correction,
                review_mode=review_mode,
                validation=validation,
                input_tokens=output.input_tokens,
                output_tokens=output.output_tokens,
                cost_usd=output.cost_usd,
                cost_source=output.cost_source,
                provider_request_id=output.provider_request_id,
                reported_model_id=output.reported_model_id,
                cached_tokens=output.cached_tokens,
                latency_ms=output.latency_ms,
                finish_reason=output.finish_reason,
                attempt_count=output.attempt_count,
            )
        )
        return output, validation

    @staticmethod
    def _paused(
        request: RoutingRequest,
        records: list[ModelCallRecord],
        reason: str,
        primary_output: str | None = None,
    ) -> RoutingResult:
        return RoutingResult(
            request_id=request.request_id,
            status=RoutingStatus.PAUSED,
            permission_level=request.permission_level,
            primary_output=primary_output,
            review_output=None,
            records=tuple(records),
            pause_reason=reason,
            review_independence=ReviewIndependence.NOT_REVIEWED,
        )
