"""Versioned, strict design contracts; no numerical backends imported."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import Field, JsonValue, RootModel, create_model, field_validator, model_validator

from llm_materials.contracts.common import NonEmptyStr, StrictContract
from llm_materials.knowledge.contracts import ArtifactRef

from .tabular_candidates import ProposalSpecV2

Finite = Annotated[float, Field(allow_inf_nan=False)]
Positive = Annotated[Finite, Field(gt=0)]
Count = Annotated[int, Field(ge=1)]


def safe_relative(value: str) -> str:
    ArtifactRef(relative_path=value, sha256="0" * 64, size_bytes=0, media_type="application/json")
    return value


class DesignContract(StrictContract):
    @model_validator(mode="after")
    def finite_json(self):
        def inspect(value):
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("nonfinite JSON numeric value")
            if isinstance(value, dict):
                for child in value.values():
                    inspect(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    inspect(child)

        inspect(self.model_dump(mode="python"))
        return self


class SiteSpec(DesignContract):
    site_id: NonEmptyStr
    species: tuple[NonEmptyStr, ...]
    lower: tuple[Finite, ...]
    upper: tuple[Finite, ...]

    @model_validator(mode="after")
    def valid_site(self):
        if (
            not self.species
            or len(set(self.species)) != len(self.species)
            or not len(self.species) == len(self.lower) == len(self.upper)
        ):
            raise ValueError("unique species and matched bounds required")
        if (
            any(not 0 <= lo <= hi <= 1 for lo, hi in zip(self.lower, self.upper, strict=True))
            or sum(self.lower) > 1 + 1e-10
            or sum(self.upper) < 1 - 1e-10
        ):
            raise ValueError("infeasible site bounds")
        return self


class ObjectiveSpec(DesignContract):
    property_id: NonEmptyStr
    unit: NonEmptyStr
    direction: Literal["min", "max", "target_band"]
    temperatures_K: tuple[Positive, ...]
    lower: Finite | None = None
    upper: Finite | None = None
    reduction: Literal["single", "mean", "max"] = "single"
    target_domain: NonEmptyStr

    @model_validator(mode="after")
    def valid_objective(self):
        if not self.temperatures_K or len(set(self.temperatures_K)) != len(self.temperatures_K):
            raise ValueError("unique temperatures required")
        if self.direction == "target_band" and (
            self.lower is None or self.upper is None or self.lower > self.upper
        ):
            raise ValueError("ordered target band required")
        return self


class StopSpec(DesignContract):
    max_rounds: Count
    max_attempts: Count
    max_candidates: Count
    success_rule_ref: ArtifactRef | None = None


class DesignTask(DesignContract):
    schema_version: Literal["material-design-task/1.0"] = "material-design-task/1.0"
    project_id: NonEmptyStr
    task_id: NonEmptyStr
    version: Count
    family_id: NonEmptyStr
    sites: tuple[SiteSpec, ...]
    objective: ObjectiveSpec
    fixed_conditions: dict[str, JsonValue] = Field(default_factory=dict)
    constraints_ref: ArtifactRef | None = None
    method_ids: tuple[NonEmptyStr, ...]
    source_refs: tuple[ArtifactRef, ...] = ()
    budget_scope_ref: ArtifactRef | None = None
    stop: StopSpec
    report_path: NonEmptyStr
    test_only: bool
    _path = field_validator("report_path")(safe_relative)

    @model_validator(mode="after")
    def unique_sites(self):
        if (
            not self.sites
            or len({s.site_id for s in self.sites}) != len(self.sites)
            or not self.method_ids
        ):
            raise ValueError("sites and methods required")
        return self


class DatasetRequest(DesignContract):
    task_ref: ArtifactRef
    export_refs: Annotated[tuple[ArtifactRef, ...], Field(min_length=1)]
    mapping_ref: ArtifactRef
    split_spec_ref: ArtifactRef
    output_prefix: str
    _path = field_validator("output_prefix")(safe_relative)


class DatasetSnapshot(DesignContract):
    schema_version: Literal["material-design-dataset/1.0"] = "material-design-dataset/1.0"
    task_ref: ArtifactRef
    source_refs: tuple[ArtifactRef, ...]
    mapping_ref: ArtifactRef
    rows_ref: ArtifactRef
    split_ref: ArtifactRef
    coverage_ref: ArtifactRef
    transform_ref: ArtifactRef
    raw_rows: Annotated[int, Field(ge=0)]
    independent_groups: Annotated[int, Field(ge=0)]
    source_counts: dict[str, Annotated[int, Field(ge=0)]]
    excluded_ref: ArtifactRef


class DesignRow(DesignContract):
    row_id: NonEmptyStr
    group_id: NonEmptyStr
    source_record_id: NonEmptyStr
    site_fractions: dict[str, dict[str, Finite]] = Field(default_factory=dict)
    temperature_K: Positive | None = None
    value: Finite | None = None
    unit: str | None = None
    domain: NonEmptyStr
    origin: Literal["experiment", "calculation", "derived", "prediction"]
    value_semantics: Literal["point", "interval", "missing"] = "point"
    bounds: dict[str, JsonValue] | None = None
    source_ref: ArtifactRef
    locator: dict[str, JsonValue] = Field(default_factory=dict)
    method_identity: NonEmptyStr | None = None
    quality: dict[str, JsonValue] = Field(default_factory=dict)
    missing_fields: tuple[str, ...] = ()

    @model_validator(mode="after")
    def values(self):
        if self.value_semantics != "point" and self.value is not None:
            raise ValueError("interval/missing is not a scalar label")
        if self.value_semantics == "interval":
            if self.bounds is None or set(self.bounds) != {"lower", "upper"}:
                raise ValueError("interval requires explicit lower and upper bounds")
            lo, hi = self.bounds["lower"], self.bounds["upper"]
            if (
                any(type(v) not in (int, float) or not math.isfinite(v) for v in (lo, hi))
                or lo > hi
            ):
                raise ValueError("finite ordered interval required")
        for fractions in self.site_fractions.values():
            if (
                any(not 0 <= v <= 1 for v in fractions.values())
                or abs(sum(fractions.values()) - 1) > 1e-10
            ):
                raise ValueError("invalid site composition")
        return self


class ObservationRecord(DesignRow):
    origin: Literal["experiment", "calculation"]
    candidate_id: str | None = None
    measurement_status: Literal["success", "failed", "pending"] = "success"


class NumericFeatureSpec(DesignContract):
    """One named, ordered numeric input. Missing inputs are never imputed."""

    name: NonEmptyStr
    role: Literal["composition", "condition"]
    unit: NonEmptyStr
    required: Literal[True] = True
    component: NonEmptyStr | None = None


CompositionBasis = Literal["mass_fraction", "atomic_fraction", "mole_fraction", "volume_fraction"]
CompositionStatus = Literal["reported", "explicit_zero", "not_reported"]
EvaluationMode = Literal["functional_fit", "grouped_evaluation"]
StrictFinite = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class CompositionSpec(DesignContract):
    species_kind: Literal["element", "compound"]
    basis: CompositionBasis
    ordered_components: tuple[NonEmptyStr, ...]
    balance_component: NonEmptyStr | None = None
    total: StrictFinite = 1.0
    tolerance: StrictFinite = 1e-10
    search_bounds: dict[NonEmptyStr, tuple[StrictFinite, StrictFinite]]


class RepresentationSpec(DesignContract):
    kind: Literal["tabular_composition_v1"] = "tabular_composition_v1"
    feature_specs: tuple[NumericFeatureSpec, ...]
    composition_spec: CompositionSpec
    condition_roles: dict[NonEmptyStr, Literal["feature", "fixed", "evidence"]] = Field(
        default_factory=dict
    )

    @model_validator(mode="after")
    def checked_coordinates(self):
        from .representation import validate_representation

        validate_representation(self.model_dump(mode="json"))
        return self


class ObjectiveSpecV2(DesignContract):
    property_id: NonEmptyStr
    unit: NonEmptyStr
    direction: Literal["min", "max", "target_band"]
    temperatures_K: tuple[Positive, ...] = ()
    lower: Finite | None = None
    upper: Finite | None = None
    reduction: Literal["single", "mean", "max"] = "single"
    target_domain: NonEmptyStr

    @model_validator(mode="after")
    def valid_objective(self):
        if len(set(self.temperatures_K)) != len(self.temperatures_K):
            raise ValueError("unique temperatures required")
        if self.direction == "target_band" and (
            self.lower is None or self.upper is None or self.lower > self.upper
        ):
            raise ValueError("ordered target band required")
        return self


class TaskV2(DesignContract):
    schema_version: Literal["material-design-task/2.0"] = "material-design-task/2.0"
    project_id: NonEmptyStr
    task_id: NonEmptyStr
    version: Count
    family_id: NonEmptyStr
    objective: ObjectiveSpecV2
    representation: RepresentationSpec
    label_definition: NonEmptyStr
    evaluation_mode: EvaluationMode
    fixed_conditions: dict[str, JsonValue] = Field(default_factory=dict)
    constraints_ref: ArtifactRef | None = None
    method_ids: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    source_refs: tuple[ArtifactRef, ...] = ()
    budget_scope_ref: ArtifactRef | None = None
    stop: StopSpec
    report_path: NonEmptyStr
    test_only: bool
    _path = field_validator("report_path")(safe_relative)

    @model_validator(mode="after")
    def checked_conditions(self):
        roles = self.representation.condition_roles
        if set(self.fixed_conditions) != {key for key, role in roles.items() if role == "fixed"}:
            raise ValueError("fixed conditions must match explicit fixed roles")
        if self.objective.temperatures_K and roles.get("temperature_K") not in ("fixed", "feature"):
            raise ValueError(
                "temperature objective requires an explicit temperature condition role"
            )
        if len(set(self.method_ids)) != len(self.method_ids):
            raise ValueError("method identifiers must be unique")
        return self


class SourceDatum(DesignContract):
    record_id: NonEmptyStr
    source_ref: ArtifactRef
    locator: dict[str, JsonValue]
    value: StrictFinite
    unit: NonEmptyStr


class DesignRowV2(DesignRow):
    # No sites are required. The inherited fields retain value and provenance semantics.
    composition: dict[NonEmptyStr, StrictFinite | None]
    composition_basis: CompositionBasis
    composition_unit: NonEmptyStr
    composition_status: dict[NonEmptyStr, CompositionStatus]
    composition_complete: bool = False
    original_locator: dict[str, JsonValue] | None = None
    projected_composition: dict[NonEmptyStr, StrictFinite] | None = None
    projection_rule: NonEmptyStr | None = None
    model_features: dict[NonEmptyStr, StrictFinite | None]
    derived_from: tuple[SourceDatum, ...] = ()
    derivation_rule: NonEmptyStr | None = None
    source_origin: Literal["experiment", "calculation"] | None = None

    @model_validator(mode="after")
    def checked_original(self):
        from .representation import unit_total

        unit_total(self.composition_basis, self.composition_unit)
        if self.site_fractions:
            raise ValueError("table rows cannot also declare site fractions")
        if set(self.composition) != set(self.composition_status) or not self.composition:
            raise ValueError("composition reporting status must cover every declared component")
        for name, value in self.composition.items():
            state = self.composition_status[name]
            if (
                (state == "not_reported" and value is not None)
                or (state == "explicit_zero" and value != 0)
                or (state == "reported" and (value is None or value <= 0))
            ):
                raise ValueError("composition value differs from reporting status")
        if self.composition_complete and any(value is None for value in self.composition.values()):
            raise ValueError("complete composition cannot have unreported values")
        if (self.projected_composition is None) != (self.projection_rule is None):
            raise ValueError("projected composition requires a named projection rule")
        if self.origin == "derived":
            if not self.derived_from or self.derivation_rule is None or self.source_origin is None:
                raise ValueError("derived label requires underlying observations and named rule")
        elif (
            self.derived_from or self.derivation_rule is not None or self.source_origin is not None
        ):
            raise ValueError("derivation metadata requires derived label identity")
        return self


class DatasetSnapshotV2(DesignContract):
    schema_version: Literal["material-design-dataset/2.0"] = "material-design-dataset/2.0"
    task_ref: ArtifactRef
    source_refs: tuple[ArtifactRef, ...]
    mapping_ref: ArtifactRef
    rows_ref: ArtifactRef
    split_ref: ArtifactRef
    coverage_ref: ArtifactRef
    transform_ref: ArtifactRef
    raw_rows: Annotated[int, Field(ge=0)]
    independent_groups: Annotated[int, Field(ge=0)]
    source_counts: dict[str, Annotated[int, Field(ge=0)]]
    excluded_ref: ArtifactRef
    split_spec_ref: ArtifactRef
    feature_order: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    training_coverage_ref: ArtifactRef
    search_constraints_ref: ArtifactRef
    evaluation_mode: EvaluationMode


def parse_task(raw) -> DesignTask | TaskV2:
    if isinstance(raw, (DesignTask, TaskV2)):
        return raw
    if raw.get("schema_version") == "material-design-task/2.0":
        return TaskV2.model_validate(raw)
    return DesignTask.model_validate(raw)


def parse_snapshot(raw) -> DatasetSnapshot | DatasetSnapshotV2:
    if isinstance(raw, (DatasetSnapshot, DatasetSnapshotV2)):
        return raw
    if raw.get("schema_version") == "material-design-dataset/2.0":
        return DatasetSnapshotV2.model_validate(raw)
    return DatasetSnapshot.model_validate(raw)


class ModelBundle(DesignContract):
    schema_version: Literal["material-design-model/1.0"] = "material-design-model/1.0"
    method_id: NonEmptyStr
    task_ref: ArtifactRef
    dataset_ref: ArtifactRef
    environment_ref: ArtifactRef
    parameter_ref: ArtifactRef
    parent_model_ref: ArtifactRef | None = None
    model_ref: ArtifactRef
    transform_ref: ArtifactRef
    evaluation_ref: ArtifactRef
    training_receipt_ref: ArtifactRef


def model_parameter_rules(method_id: str):
    # Frozen first-release recipe; no hyperparameter-search surface.
    gp = {"normalize_y": True, "n_restarts_optimizer": 0, "alpha": 1e-8}
    mlp = {
        "hidden_layer_sizes": [32, 16],
        "activation": "tanh",
        "solver": "adam",
        "alpha": 0.001,
        "batch_size": 32,
        "warm_start": True,
        "tol": 0,
        "n_iter_no_change": 1000,
        "early_stopping": False,
    }
    fixed = {
        "dummy_mean": {},
        "gp": gp,
        "delta_gp": gp,
        "hist_gradient_boosting": {
            "max_leaf_nodes": 7,
            "min_samples_leaf": 5,
            "l2_regularization": 1,
            "early_stopping": False,
        },
        "mlp_scratch": mlp,
        "mlp_transfer": mlp,
        "cvae": {"latent_dim": 2, "hidden": [32, 16], "batch_size": 32, "lr": 0.001},
    }[method_id]
    bounds = {
        "mlp_scratch": {"max_iter": 200},
        "mlp_transfer": {"max_iter": 200, "source_epochs": 200, "adaptation_epochs": 100},
        "hist_gradient_boosting": {"max_iter": 100},
        "cvae": {"n_epochs": 100},
    }.get(method_id, {})
    extras = set()
    if method_id not in ("dummy_mean", "cvae"):
        extras.add("random_state")
    if method_id.startswith("mlp_"):
        extras.add("learning_rate_init")
    return fixed, bounds, extras


class ModelSpec(DesignContract):
    method_id: Literal[
        "dummy_mean",
        "gp",
        "hist_gradient_boosting",
        "mlp_scratch",
        "mlp_transfer",
        "delta_gp",
        "cvae",
    ]
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    parent_model_ref: ArtifactRef | None = None
    training_domain: NonEmptyStr
    transform_policy: Literal["train_only", "source_frozen"] = "train_only"

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema, handler):
        schema = handler(core_schema)
        rules = []
        for method in (
            "dummy_mean",
            "gp",
            "delta_gp",
            "hist_gradient_boosting",
            "mlp_scratch",
            "mlp_transfer",
            "cvae",
        ):
            fixed, bounds, extras = model_parameter_rules(method)
            properties = {key: {"const": value} for key, value in fixed.items()}
            properties.update(
                {
                    key: {"type": "integer", "minimum": 1, "maximum": limit}
                    for key, limit in bounds.items()
                }
            )
            if "random_state" in extras:
                properties["random_state"] = {"type": "integer", "minimum": 0, "maximum": 2**32 - 1}
            if "learning_rate_init" in extras:
                properties["learning_rate_init"] = {
                    "enum": [0.001, 0.0003, 0.0001] if method == "mlp_transfer" else [0.001, 0.0003]
                }
            rules.append(
                {
                    "if": {"properties": {"method_id": {"const": method}}},
                    "then": {
                        "properties": {
                            "parameters": {
                                "type": "object",
                                "properties": properties,
                                "additionalProperties": False,
                            }
                        }
                    },
                }
            )
        schema["allOf"] = rules
        return schema

    @model_validator(mode="after")
    def safe_parameters(self):
        fixed, bounds, extras = model_parameter_rules(self.method_id)
        if set(self.parameters) - set(fixed) - set(bounds) - extras:
            raise ValueError("unsupported parameters for this method")
        for key, value in self.parameters.items():
            if key in fixed:
                expected = fixed[key]
                if isinstance(expected, bool):
                    valid = type(value) is bool and value == expected
                elif isinstance(expected, (int, float)):
                    valid = (
                        type(value) in (int, float) and math.isfinite(value) and value == expected
                    )
                else:
                    valid = value == expected
                if not valid:
                    raise ValueError("parameter differs from approved fixed recipe: " + key)
            elif key in bounds:
                if type(value) is not int or not 1 <= value <= bounds[key]:
                    raise ValueError("integer parameter exceeds approved bound: " + key)
            elif key == "random_state":
                if type(value) is not int or not 0 <= value < 2**32:
                    raise ValueError("invalid random_state")
            elif key == "learning_rate_init":
                rates = (
                    (0.001, 0.0003, 0.0001) if self.method_id == "mlp_transfer" else (0.001, 0.0003)
                )
                if type(value) not in (int, float) or value not in rates:
                    raise ValueError("learning rate outside fixed source/adaptation recipe")
        return self


class TabularRidgeSpec(DesignContract):
    method_id: Literal["ridge"]
    parameters: dict[str, Literal[10]] = Field(default_factory=lambda: {"alpha": 10})
    training_domain: NonEmptyStr
    transform_policy: Literal["train_only"] = "train_only"

    @model_validator(mode="after")
    def fixed_recipe(self):
        if self.parameters != {"alpha": 10}:
            raise ValueError("tabular ridge requires the fixed alpha=10 recipe")
        return self


class ProposalSpec(DesignContract):
    route: Literal["cvae", "search", "random"]
    model_ref: ArtifactRef
    generator_ref: ArtifactRef | None = None
    domain: NonEmptyStr
    temperature_K: Positive
    target_value: Finite | None = None
    target_band: tuple[Finite, Finite] | None = None
    seed: int
    max_proposals: Annotated[int, Field(ge=1, le=4096)] = 4096
    max_candidates: Annotated[int, Field(ge=1, le=16)] = 16
    repair_tolerance: Annotated[Finite, Field(ge=0, le=1e-10)] = 1e-10
    projection_max_displacement: Annotated[Finite, Field(ge=0)] | None = None

    @model_validator(mode="after")
    def ordered_target(self):
        if self.target_band is not None and self.target_band[0] > self.target_band[1]:
            raise ValueError("ordered target band required")
        return self


class SelectionSpec(DesignContract):
    batch_size: Annotated[int, Field(ge=1, le=4)]
    performance_slots: Annotated[int, Field(ge=0)]
    exploration_slots: Annotated[int, Field(ge=0)]
    distance_metric: Literal["scaled_euclidean"] = "scaled_euclidean"
    exclude_pending: Literal[True] = True
    objective_ref: ArtifactRef
    cost_ref: ArtifactRef

    @model_validator(mode="after")
    def slots(self):
        if self.performance_slots + self.exploration_slots != self.batch_size:
            raise ValueError("slot count mismatch")
        return self


class Candidate(DesignContract):
    candidate_id: NonEmptyStr
    site_fractions: dict[str, dict[str, Finite]]
    structure_ref: ArtifactRef | None = None
    domain: NonEmptyStr
    conditions: dict[str, JsonValue]
    route: Literal["cvae", "search", "random"]
    model_refs: tuple[ArtifactRef, ...]
    predicted_mean: Finite
    predicted_std: Annotated[Finite, Field(ge=0)] | None = None
    interval: tuple[Finite, Finite] | None = None
    uncertainty_kind: Literal["none", "gp_std", "conformal_interval"]
    training_distance: Annotated[Finite, Field(ge=0)]
    feasibility: Literal["passed", "failed", "unknown"]
    reasons: tuple[NonEmptyStr, ...] = ()
    validation_state: Literal["ready", "needs_input", "insufficient_evidence"]
    pending_action_refs: tuple[ArtifactRef, ...] = ()
    group_id: NonEmptyStr | None = None

    @model_validator(mode="after")
    def uncertainty_semantics(self):
        if self.interval is not None and self.interval[0] > self.interval[1]:
            raise ValueError("ordered interval required")
        if self.uncertainty_kind == "gp_std" and self.predicted_std is None:
            raise ValueError("GP uncertainty requires standard deviation")
        if self.uncertainty_kind == "conformal_interval" and self.interval is None:
            raise ValueError("conformal uncertainty requires interval")
        if self.uncertainty_kind == "none" and (
            self.predicted_std is not None or self.interval is not None
        ):
            raise ValueError("unlabelled uncertainty")
        return self


class CandidateBatch(DesignContract):
    schema_version: Literal["material-design-candidates/1.0"] = "material-design-candidates/1.0"
    task_ref: ArtifactRef
    dataset_ref: ArtifactRef
    model_refs: tuple[ArtifactRef, ...]
    generator_ref: ArtifactRef | None = None
    candidates_ref: ArtifactRef
    feasibility_ref: ArtifactRef
    selection_ref: ArtifactRef | None = None
    domain: NonEmptyStr
    temperature_spec: dict[str, JsonValue]
    seed: int
    proposal_count: Annotated[int, Field(ge=0)]
    rejected_count: Annotated[int, Field(ge=0)]


class ObservationBatch(DesignContract):
    schema_version: Literal["material-design-observations/1.0"] = "material-design-observations/1.0"
    task_ref: ArtifactRef
    candidate_batch_ref: ArtifactRef | None = None
    records_ref: ArtifactRef
    source_files: tuple[ArtifactRef, ...]
    origin: Literal["experiment", "calculation"]
    method_identity: NonEmptyStr
    received_at: NonEmptyStr
    test_only: bool


class RoundRecord(DesignContract):
    schema_version: Literal["material-design-round/1.0"] = "material-design-round/1.0"
    task_ref: ArtifactRef
    round_id: NonEmptyStr
    dataset_ref: ArtifactRef
    model_refs: tuple[ArtifactRef, ...]
    candidate_ref: ArtifactRef
    observation_refs: tuple[ArtifactRef, ...]
    comparison_ref: ArtifactRef
    budget_snapshot_ref: ArtifactRef
    report_ref: ArtifactRef
    decision: NonEmptyStr
    reason: NonEmptyStr


class WorkerLimits(DesignContract):
    timeout_s: Annotated[int, Field(ge=1, le=300)]
    max_threads: Annotated[int, Field(ge=1, le=2)]
    max_output_bytes: Annotated[int, Field(ge=1, le=2147483648)]


class WorkerRequest(DesignContract):
    schema_version: Literal["material-design-worker-request/1.0"] = (
        "material-design-worker-request/1.0"
    )
    action_id: NonEmptyStr
    operation: Literal["fit_suite", "predict", "propose"]
    input_sha256: Annotated[str, Field(pattern="^[a-f0-9]{64}$")]
    environment_ref: ArtifactRef
    task_ref: ArtifactRef
    dataset_ref: ArtifactRef
    model_refs: tuple[ArtifactRef, ...] = ()
    model_specs: tuple[ModelSpec, ...] = ()
    output_prefix: NonEmptyStr
    seed: int
    limits: WorkerLimits
    proposal_ref: ArtifactRef | None = None
    features_ref: ArtifactRef | None = None
    _path = field_validator("output_prefix")(safe_relative)

    @model_validator(mode="after")
    def operation_inputs(self):
        if self.operation == "predict" and (self.features_ref is None or not self.model_refs):
            raise ValueError("prediction requires features and collected model references")
        if self.operation == "propose" and self.proposal_ref is None:
            raise ValueError("proposal input required")
        if self.operation == "fit_suite" and not self.model_specs:
            raise ValueError("fit suite requires model specs")
        return self


class TabularWorkerRequest(WorkerRequest):
    schema_version: Literal["material-design-worker-request/2.0"] = (
        "material-design-worker-request/2.0"
    )
    model_specs: tuple[TabularRidgeSpec, ...] = ()


def parse_worker_request(raw):
    if isinstance(raw, (WorkerRequest, TabularWorkerRequest)):
        return raw
    cls = (
        TabularWorkerRequest
        if raw.get("schema_version") == "material-design-worker-request/2.0"
        else WorkerRequest
    )
    return cls.model_validate(raw)


class WorkerResponse(DesignContract):
    schema_version: Literal["material-design-worker-response/1.0"] = (
        "material-design-worker-response/1.0"
    )
    action_id: NonEmptyStr
    input_sha256: Annotated[str, Field(pattern="^[a-f0-9]{64}$")]
    environment_sha256: Annotated[str, Field(pattern="^[a-f0-9]{64}$")]
    status: Literal["ok", "failed"]
    files: tuple[ArtifactRef, ...] = ()
    metrics_ref: ArtifactRef | None = None
    error_code: str | None = None


class RequestBase(DesignContract):
    schema_version: Literal["material-design-request/1.0"] = "material-design-request/1.0"
    action_id: NonEmptyStr


class TaskRequestBase(RequestBase):
    task_ref: ArtifactRef


def variant(name, action, fields, base=TaskRequestBase):
    return create_model(name, __base__=base, action=(Literal[action], ...), **fields)


CapabilitiesRequest = variant(
    "CapabilitiesRequest", "capabilities", {"task_ref": (ArtifactRef | None, None)}, RequestBase
)
BindTaskRequest = variant(
    "BindTaskRequest",
    "bind_task",
    {
        "task": (DesignTask | TaskV2, ...),
        "expected_version": (Annotated[int, Field(ge=0)], ...),
    },
    RequestBase,
)
PrepareDatasetRequest = variant(
    "PrepareDatasetRequest", "prepare_dataset", {"dataset_request": (DatasetRequest, ...)}
)
PrepareTrainingRequest = variant(
    "PrepareTrainingRequest",
    "prepare_training",
    {
        "dataset_ref": (ArtifactRef, ...),
        "model_specs": (tuple[ModelSpec | TabularRidgeSpec, ...], ...),
        "seed": (int, ...),
    },
)
PreparePredictionRequest = variant(
    "PreparePredictionRequest",
    "prepare_prediction",
    {
        "model_refs": (tuple[ArtifactRef, ...], ...),
        "features_ref": (ArtifactRef, ...),
        "seed": (int, ...),
    },
)
PrepareCandidatesRequest = variant(
    "PrepareCandidatesRequest",
    "prepare_candidates",
    {"proposal": (ProposalSpec | ProposalSpecV2, ...)},
)
SelectRequest = variant(
    "SelectRequest",
    "select",
    {"candidate_ref": (ArtifactRef, ...), "selection": (SelectionSpec, ...)},
)
CollectRequest = variant(
    "CollectRequest", "collect", {"execution_refs": (tuple[ArtifactRef, ...], ...)}
)
ReceiveObservationsRequest = variant(
    "ReceiveObservationsRequest", "receive_observations", {"batch": (ObservationBatch, ...)}
)
CompareRequest = variant(
    "CompareRequest",
    "compare",
    {"evaluation_refs": (tuple[ArtifactRef, ...], ...), "protocol_ref": (ArtifactRef, ...)},
)
RecordRoundRequest = variant("RecordRoundRequest", "record_round", {"record": (RoundRecord, ...)})
ResumeRequest = variant("ResumeRequest", "resume", {})
RequestUnion = Annotated[
    CapabilitiesRequest
    | BindTaskRequest
    | PrepareDatasetRequest
    | PrepareTrainingRequest
    | PreparePredictionRequest
    | PrepareCandidatesRequest
    | SelectRequest
    | CollectRequest
    | ReceiveObservationsRequest
    | CompareRequest
    | RecordRoundRequest
    | ResumeRequest,
    Field(discriminator="action"),
]


class DesignRequest(RootModel[RequestUnion]):
    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.root, name)


class DesignResponse(DesignContract):
    schema_version: Literal["material-design-response/1.0"] = "material-design-response/1.0"
    action_id: NonEmptyStr
    status: Literal["ok", "prepared", "pending", "failed", "unavailable", "no_match"]
    artifact_refs: tuple[ArtifactRef, ...] = ()
    execution_ref: ArtifactRef | None = None
    error_code: str | None = None
    remaining_gaps: tuple[str, ...] = ()
    payload: dict[str, JsonValue] = Field(default_factory=dict)
