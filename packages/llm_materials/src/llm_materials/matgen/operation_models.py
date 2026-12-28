"""Frozen, narrowly typed structure operations for the Codex runtime."""

from enum import StrEnum

from pydantic import Field, JsonValue, field_serializer, model_validator

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract

from .models import GeneratorKind, StructureArtifact, StructureFormat, StructureRequest


class StructureStepKind(StrEnum):
    IMPORT = "import"
    COLLECT_MP = "collect_mp"
    GENERATE = "generate"
    CHECK = "check"
    EXPORT = "export"


class StructureStep(StrictContract):
    step_id: NonEmptyStr
    kind: StructureStepKind
    request: StructureRequest | None = None
    formats: set[StructureFormat] = Field(default_factory=set)
    lammps_type_map: dict[int, str] | None = None
    source_refs: list[NonEmptyStr] = Field(default_factory=list)
    material_ids: list[NonEmptyStr] = Field(default_factory=list)
    surface_source_step: NonEmptyStr | None = None
    surface_candidate_index: int | None = Field(default=None, ge=0)

    @field_serializer("formats", when_used="json")
    def sorted_formats(self, values: set[StructureFormat]) -> list[str]:
        return sorted(values)

    @model_validator(mode="after")
    def validate_step(self) -> "StructureStep":
        if self.kind is StructureStepKind.GENERATE:
            if (
                self.request is None
                or self.formats
                or self.lammps_type_map
                or self.source_refs
                or self.material_ids
            ):
                raise ValueError("generate requires request and no export-only fields")
            if self.request.generator is GeneratorKind.ADSORPTION:
                if self.surface_source_step is None or self.surface_candidate_index is None:
                    raise ValueError("adsorption requires a selected prior surface candidate")
            elif self.surface_source_step is not None or self.surface_candidate_index is not None:
                raise ValueError("surface selection fields belong to adsorption only")
        elif self.kind is StructureStepKind.IMPORT:
            if (
                self.request is not None
                or not self.source_refs
                or self.material_ids
                or self.formats
                or self.lammps_type_map
            ):
                raise ValueError("import requires project-relative source_refs only")
        elif self.kind is StructureStepKind.COLLECT_MP:
            if (
                self.request is not None
                or not self.material_ids
                or self.source_refs
                or self.formats
                or self.lammps_type_map
            ):
                raise ValueError("collect_mp requires explicit material_ids only")
            if len(self.material_ids) > 20 or len(set(self.material_ids)) != len(self.material_ids):
                raise ValueError("collect_mp requires at most 20 unique material IDs")
        elif self.request is not None:
            raise ValueError("check/export consume the preceding generated artifacts")
        elif self.kind is StructureStepKind.EXPORT and not self.formats:
            raise ValueError("export requires at least one format")
        elif self.kind is StructureStepKind.CHECK and (self.formats or self.lammps_type_map):
            raise ValueError("check has no export fields")
        return self


class StructureOperationRequest(StrictContract):
    operation_id: NonEmptyStr
    steps: list[StructureStep] = Field(min_length=1, max_length=20)
    required_elements: set[str] = Field(default_factory=set)
    max_total_structures: int = Field(default=100, ge=1, le=1000)

    @field_serializer("required_elements", when_used="json")
    def sorted_elements(self, values: set[str]) -> list[str]:
        return sorted(values)

    @model_validator(mode="after")
    def validate_order(self) -> "StructureOperationRequest":
        if not any(step.kind is StructureStepKind.GENERATE for step in self.steps):
            raise ValueError("structure operation requires at least one generate step")
        seen: set[str] = set()
        surface_steps: set[str] = set()
        generated = False
        for step in self.steps:
            if step.kind in {StructureStepKind.IMPORT, StructureStepKind.COLLECT_MP} and generated:
                raise ValueError("source steps must precede generation")
            if step.kind in {StructureStepKind.CHECK, StructureStepKind.EXPORT} and not generated:
                raise ValueError("check/export requires a preceding generation")
            if step.request is not None:
                if step.request.generator is GeneratorKind.ADSORPTION:
                    if step.surface_source_step not in surface_steps:
                        raise ValueError("adsorption must follow the named surface generation step")
                    if not step.request.input_refs[0].startswith(
                        f"@step:{step.surface_source_step}:"
                    ):
                        raise ValueError("adsorption slab must reference the selected surface step")
                for ref in step.request.input_refs:
                    if ref.startswith("@step:"):
                        parts = ref.split(":")
                        if len(parts) != 3 or parts[1] not in seen or not parts[2].isdigit():
                            raise ValueError(
                                "dynamic input must reference an earlier step and index"
                            )
            generated |= step.kind is StructureStepKind.GENERATE
            if step.request is not None and step.request.generator is GeneratorKind.SURFACE:
                surface_steps.add(step.step_id)
            seen.add(step.step_id)
        identifiers = [step.step_id for step in self.steps]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("structure step IDs must be unique")
        return self


class StructureOperationResult(StrictContract):
    operation_id: NonEmptyStr
    manifest_hash: Sha256Hex
    state: str
    outputs: list[StructureArtifact] = Field(default_factory=list)
    sources: dict[str, list[str]] = Field(default_factory=dict)
    checks: list[dict[str, JsonValue]] = Field(default_factory=list)
    exports: list[dict[str, JsonValue]] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    next_actions: list[str] = Field(default_factory=list)


def validate_generation_parameters(operation):
    """Check local requests against MatGen's own models without running a generator."""
    from llm_matgen.services.generation import default_generator_registry
    from .adapter import GENERATOR_NAMES, SEEDED_GENERATORS

    registry = default_generator_registry()
    for step in operation.steps:
        request = step.request
        if not request:
            continue
        name = GENERATOR_NAMES.get(request.generator.value, request.generator.value)
        params = dict(request.parameters)
        if name in SEEDED_GENERATORS:
            params["seed"] = request.seed
        if name == "adsorption":
            for key in ("anchor_index", "reference_axis", "charge", "spin_multiplicity", "denticity", "rigid"):
                params.pop(key, None)
        for key, limit in (("max_structures", request.max_structures),
                           ("max_atoms_per_structure", request.max_atoms)):
            if params.setdefault(key, limit) > limit:
                raise ValueError(f"{operation.operation_id}/{step.step_id}: {key} exceeds limit")
        if name not in registry:
            raise ValueError(f"unknown MatGen generator: {name}")
        try:
            registry[name].params_model.model_validate(params)
        except ValueError as error:
            raise ValueError(f"{operation.operation_id}/{step.step_id}: {error}") from error
