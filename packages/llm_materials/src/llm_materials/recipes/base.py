"""Immutable, hash-bound contracts for executable simulation recipes."""

from enum import StrEnum
from typing import Annotated, Any, Literal, Self

from pydantic import Field, model_validator

from llm_materials.contracts.common import NonEmptyStr, NumericRange, Sha256Hex, StrictContract
from llm_materials.workflow.approval import content_hash


class PropertyKind(StrEnum):
    LOCAL_STRESS_DISTORTION = "local_stress_distortion"
    ELASTIC = "elastic"
    DIFFUSION = "diffusion"
    THERMAL_CONDUCTIVITY = "thermal_conductivity"
    SHEAR_VISCOSITY = "shear_viscosity"


class ParameterKind(StrEnum):
    NUMBER = "number"
    INTEGER = "integer"
    STRING = "string"
    BOOLEAN = "boolean"
    ARRAY = "array"
    OBJECT = "object"


class RuleSeverity(StrEnum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class RecipeApplicability(StrictContract):
    material_systems: Annotated[list[NonEmptyStr], Field(min_length=1)]
    structure_types: Annotated[list[NonEmptyStr], Field(min_length=1)]
    temperature_range_K: NumericRange
    pressure_range_GPa: NumericRange
    required_model_properties: Annotated[list[NonEmptyStr], Field(min_length=1)]


class ParameterDefinition(StrictContract):
    kind: ParameterKind
    unit: NonEmptyStr | None
    description: NonEmptyStr


class RecipeStage(StrictContract):
    stage_id: NonEmptyStr
    purpose: NonEmptyStr
    ensemble: NonEmptyStr
    parameters: dict[NonEmptyStr, Any]
    expected_outputs: list[NonEmptyStr]


class ArtifactExpectation(StrictContract):
    path: NonEmptyStr
    artifact_kind: NonEmptyStr
    required: bool
    unit: NonEmptyStr | None


class ValidationRule(StrictContract):
    rule_id: NonEmptyStr
    severity: RuleSeverity
    description: NonEmptyStr


class RecoveryRule(StrictContract):
    failure_code: NonEmptyStr
    action: NonEmptyStr
    max_applications: Annotated[int, Field(ge=0)]


class RecipeCardPayload(StrictContract):
    recipe_id: NonEmptyStr
    recipe_version: Annotated[int, Field(ge=1)]
    property_kind: PropertyKind
    applicability: RecipeApplicability
    evidence_refs: Annotated[list[NonEmptyStr], Field(min_length=1)]
    parameter_schema: Annotated[dict[NonEmptyStr, ParameterDefinition], Field(min_length=1)]
    parameter_values: Annotated[dict[NonEmptyStr, Any], Field(min_length=1)]
    adjustable_ranges: dict[NonEmptyStr, NumericRange]
    stages: Annotated[list[RecipeStage], Field(min_length=1)]
    expected_outputs: Annotated[list[ArtifactExpectation], Field(min_length=1)]
    validation_rules: Annotated[list[ValidationRule], Field(min_length=1)]
    analysis_contract: Annotated[dict[NonEmptyStr, Any], Field(min_length=1)]
    recovery_rules: list[RecoveryRule]
    stop_conditions: Annotated[list[NonEmptyStr], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_parameter_values(self) -> "RecipeCardPayload":
        schema_keys = set(self.parameter_schema)
        value_keys = set(self.parameter_values)
        if value_keys != schema_keys:
            missing = sorted(schema_keys - value_keys)
            extra = sorted(value_keys - schema_keys)
            raise ValueError(
                f"parameter_values keys differ from schema; missing={missing}, extra={extra}"
            )
        for name, definition in self.parameter_schema.items():
            value = self.parameter_values[name]
            if not _matches_kind(value, definition.kind):
                raise ValueError(f"parameter {name} does not match kind {definition.kind}")
        for name, bounds in self.adjustable_ranges.items():
            if name not in self.parameter_schema:
                raise ValueError(f"adjustable range references unknown parameter {name}")
            value = self.parameter_values[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"adjustable parameter {name} must be numeric")
            if not bounds.minimum <= float(value) <= bounds.maximum:
                raise ValueError(f"adjustable parameter {name} is outside its allowed range")
        return self


def _matches_kind(value: Any, kind: ParameterKind) -> bool:
    if kind is ParameterKind.NUMBER:
        return not isinstance(value, bool) and isinstance(value, (int, float))
    if kind is ParameterKind.INTEGER:
        return not isinstance(value, bool) and isinstance(value, int)
    if kind is ParameterKind.STRING:
        return isinstance(value, str)
    if kind is ParameterKind.BOOLEAN:
        return isinstance(value, bool)
    if kind is ParameterKind.ARRAY:
        return isinstance(value, list)
    return isinstance(value, dict)


class RecipeCard(RecipeCardPayload):
    content_hash: Sha256Hex

    @classmethod
    def create(cls, **data: Any) -> Self:
        payload = RecipeCardPayload.model_validate(data)
        normalized = payload.model_dump(mode="json")
        return cls.model_validate({**normalized, "content_hash": content_hash(normalized)})

    @property
    def definition_hash(self) -> str:
        return content_hash(self, ignored_fields={"content_hash", "parameter_values"})

    def assert_integrity(self) -> None:
        expected = content_hash(self, ignored_fields={"content_hash"})
        if self.content_hash != expected:
            raise ValueError("content_hash does not match canonical recipe content")

    @model_validator(mode="after")
    def validate_content_hash(self) -> "RecipeCard":
        self.assert_integrity()
        return self


class ElasticRecipeCard(RecipeCard):
    property_kind: Literal[PropertyKind.ELASTIC]


class DiffusionRecipeCard(RecipeCard):
    property_kind: Literal[PropertyKind.DIFFUSION]


class ThermalConductivityRecipeCard(RecipeCard):
    property_kind: Literal[PropertyKind.THERMAL_CONDUCTIVITY]


class ViscosityRecipeCard(RecipeCard):
    property_kind: Literal[PropertyKind.SHEAR_VISCOSITY]
