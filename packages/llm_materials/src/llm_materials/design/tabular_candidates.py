"""Versioned contracts for tabular proposal inputs and collected evidence."""

from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import Field, JsonValue, model_validator

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.knowledge.contracts import ArtifactRef

Finite = Annotated[float, Field(allow_inf_nan=False)]
NonNegative = Annotated[Finite, Field(ge=0)]
Count = Annotated[int, Field(strict=True, ge=0)]
ProposalLimit = Annotated[int, Field(strict=True, ge=1, le=4096)]
CandidateLimit = Annotated[int, Field(strict=True, ge=1, le=16)]
Route = Literal["cvae", "random"]
Basis = Literal["mass_fraction", "atomic_fraction", "mole_fraction", "volume_fraction"]


class TabularContract(StrictContract):
    @model_validator(mode="after")
    def finite_json(self):
        json.dumps(self.model_dump(mode="json"), allow_nan=False)
        return self


class ProposalSpecV2(TabularContract):
    schema_version: Literal["material-design-proposal/2.0"] = "material-design-proposal/2.0"
    route: Route
    model_ref: ArtifactRef
    generator_ref: ArtifactRef | None = None
    previous_candidates_ref: ArtifactRef | None = None
    known_compositions_ref: ArtifactRef | None = None
    domain: NonEmptyStr
    conditions: dict[NonEmptyStr, JsonValue] = Field(default_factory=dict)
    target_value: Finite | None = None
    seed: Annotated[int, Field(strict=True, ge=0, le=4294967295)]
    max_proposals: ProposalLimit = 4096
    max_proxy_evaluations: ProposalLimit = 4096
    max_candidates: CandidateLimit = 16
    rounding_decimals: Annotated[int, Field(strict=True, ge=0, le=12)] | None = None

    @model_validator(mode="after")
    def compatible_inputs(self):
        if self.route == "cvae" and self.target_value is None:
            raise ValueError("CVAE requires a target-domain observed-scale conditioning value")
        if self.route != "cvae" and (
            self.target_value is not None or self.generator_ref is not None
        ):
            raise ValueError("generator and conditioning value are CVAE inputs")
        if self.max_candidates > min(self.max_proposals, self.max_proxy_evaluations):
            raise ValueError("candidate limit exceeds proposal or prediction budget")
        return self


class FeatureRangeCheck(TabularContract):
    value: Finite
    minimum: Finite
    maximum: Finite
    status: Literal["below_training_minimum", "above_training_maximum", "within_training_range"]

    @model_validator(mode="after")
    def consistent_range(self):
        if self.minimum > self.maximum:
            raise ValueError("ordered training range required")
        expected = (
            "below_training_minimum"
            if self.value < self.minimum
            else "above_training_maximum"
            if self.value > self.maximum
            else "within_training_range"
        )
        if self.status != expected:
            raise ValueError("range status differs from reported coverage")
        return self


class NearestTrainingRecord(TabularContract):
    row_id: NonEmptyStr
    group_id: NonEmptyStr
    source_record_id: NonEmptyStr
    source_ref: ArtifactRef
    locator: dict[str, JsonValue]
    distance: NonNegative
    metric: Literal["training_standardized_euclidean"]


class PredictionAssessment(TabularContract):
    value_kind: Literal["model_prediction"]
    intended_use: Literal["functional_score", "prediction"]
    modeled_features: tuple[NonEmptyStr, ...]
    unmodeled_components: tuple[NonEmptyStr, ...]
    unreported_components: tuple[NonEmptyStr, ...]
    coverage_status: Literal["outside_training_feature_range", "within_marginal_training_ranges"]
    per_feature_range_check: dict[NonEmptyStr, FeatureRangeCheck]
    combination_coverage: Literal["not_assessed"]
    condition_gaps: tuple[NonEmptyStr, ...]
    label_definition: NonEmptyStr
    evaluation_status: Literal["evaluated", "not_evaluated"]
    evaluation_ref: ArtifactRef | None = None
    uncertainty_kind: Literal["none", "conformal_interval"]
    uncertainty_ref: ArtifactRef | None = None
    training_coverage_ref: ArtifactRef
    search_constraints_ref: ArtifactRef
    dataset_ref: ArtifactRef
    task_sha256: Sha256Hex
    model_ref: ArtifactRef
    training_execution_ref: ArtifactRef
    execution_action_id: NonEmptyStr
    nearest_training_record: NearestTrainingRecord

    @model_validator(mode="after")
    def consistent_assessment(self):
        if (
            len(set(self.modeled_features)) != len(self.modeled_features)
            or set(self.modeled_features) != self.per_feature_range_check.keys()
        ):
            raise ValueError("range findings must cover each modeled feature exactly once")
        if set(self.unmodeled_components) & set(self.unreported_components):
            raise ValueError("distinct evidence categories required for composition")
        outside = any(
            result.status != "within_training_range"
            for result in self.per_feature_range_check.values()
        )
        if (self.coverage_status == "outside_training_feature_range") != outside:
            raise ValueError("coverage summary differs from feature findings")
        if self.intended_use == "functional_score" and (
            self.evaluation_status != "not_evaluated" or self.uncertainty_kind != "none"
        ):
            raise ValueError("functional score cannot claim evaluation or uncertainty")
        if self.evaluation_status == "evaluated" and self.evaluation_ref is None:
            raise ValueError("evaluated predictions require a named evaluation artifact")
        if (self.uncertainty_kind == "none") != (self.uncertainty_ref is None):
            raise ValueError("uncertainty requires matching calibration evidence")
        return self


class CandidateV2(TabularContract):
    schema_version: Literal["material-design-candidate/2.0"] = "material-design-candidate/2.0"
    candidate_id: NonEmptyStr
    composition: dict[NonEmptyStr, NonNegative]
    composition_basis: Basis
    conditions: dict[NonEmptyStr, JsonValue]
    domain: NonEmptyStr
    route: Route
    model_refs: tuple[ArtifactRef, ...]
    predicted_mean: Finite
    interval: tuple[Finite, Finite] | None = None
    uncertainty_kind: Literal["none", "conformal_interval"]
    training_distance: NonNegative
    feasibility: Literal["passed", "failed", "unknown"]
    reasons: tuple[NonEmptyStr, ...] = ()
    validation_state: Literal["ready", "needs_input", "insufficient_evidence"]
    pending_action_refs: tuple[ArtifactRef, ...] = ()
    group_id: NonEmptyStr | None = None
    assessment: PredictionAssessment

    @model_validator(mode="after")
    def bound_assessment(self):
        if self.model_refs != (self.assessment.model_ref,):
            raise ValueError("prediction assessment refers to a different model")
        if self.training_distance != self.assessment.nearest_training_record.distance:
            raise ValueError("reported nearest training distance differs")
        if self.uncertainty_kind != self.assessment.uncertainty_kind or (
            (self.uncertainty_kind == "none") != (self.interval is None)
        ):
            raise ValueError("uncertainty and calibration assessment differ")
        if self.interval is not None and self.interval[0] > self.interval[1]:
            raise ValueError("ordered prediction interval required")
        return self


class ProposalCounts(TabularContract):
    raw: Count
    legal: Count
    known_coordinate: Count
    duplicate_within_route: Count
    duplicate_cross_route: Count | None = None
    legal_new: Count
    scored: Count
    retained: Count

    @model_validator(mode="after")
    def reconciled(self):
        if not self.raw >= self.legal >= self.legal_new >= self.scored >= self.retained:
            raise ValueError("inconsistent proposal counts")
        if self.legal != (
            self.known_coordinate
            + self.duplicate_within_route
            + (self.duplicate_cross_route or 0)
            + self.legal_new
        ):
            raise ValueError("proposal rejection counts do not reconcile")
        return self


class CandidateBatchV2(TabularContract):
    schema_version: Literal["material-design-candidates/2.0"] = "material-design-candidates/2.0"
    task_ref: ArtifactRef
    dataset_ref: ArtifactRef
    model_refs: tuple[ArtifactRef, ...]
    generator_ref: ArtifactRef | None = None
    candidates_ref: ArtifactRef
    feasibility_ref: ArtifactRef
    selection_ref: ArtifactRef | None = None
    generation_ref: ArtifactRef
    raw_proposals_ref: ArtifactRef
    execution_receipt_ref: ArtifactRef
    domain: NonEmptyStr
    conditions: dict[NonEmptyStr, JsonValue]
    route: Route
    seed: int
    proposal_counts: ProposalCounts


def parse_candidate(raw):
    if raw.get("schema_version") == "material-design-candidate/2.0":
        return CandidateV2.model_validate(raw)
    from .contracts import Candidate

    return Candidate.model_validate(raw)


def parse_candidate_batch(raw):
    if raw.get("schema_version") == "material-design-candidates/2.0":
        return CandidateBatchV2.model_validate(raw)
    from .contracts import CandidateBatch

    return CandidateBatch.model_validate(raw)
