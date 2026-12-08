"""Strict contracts for the LLM-MatGen adapter."""

from enum import StrEnum
from pathlib import Path
from typing import Annotated

from pydantic import Field, JsonValue, field_serializer, field_validator, model_validator

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract


class GeneratorKind(StrEnum):
    VACANCY = "vacancy"
    INTERSTITIAL = "interstitial"
    DOPING = "doping"
    SOLID_SOLUTION = "solid_solution"
    SURFACE = "surface"
    GRAIN_BOUNDARY = "grain_boundary"
    STACKING_FAULT = "stacking_fault"
    INTERFACE = "interface"
    DISLOCATION = "dislocation"
    ADSORPTION = "adsorption"


class StructureFormat(StrEnum):
    POSCAR = "poscar"
    CIF = "cif"
    LAMMPS_DATA = "lammps-data"


class TrajectoryInputFormat(StrEnum):
    DEEPMD = "deepmd"
    EXTXYZ = "extxyz"
    LAMMPS_DUMP_TEXT = "lammps-dump-text"
    TRAJ = "traj"
    VASP_XDATCAR = "vasp-xdatcar"


class TrajectoryCheck(StrEnum):
    OVERLAP = "overlap"
    FORCE = "force"
    COORDINATION = "coordination"
    CELL = "cell"
    CONTINUITY = "continuity"


class SamplingMethod(StrEnum):
    ALL = "all"
    UNIFORM = "uniform"
    RANDOM = "random"
    RDF_FPS = "rdf-fps"
    SOAP_FPS = "soap-fps"


class FeatureStatus(StrictContract):
    available: bool
    reason: str
    install_hint: NonEmptyStr


class MatGenCapabilities(StrictContract):
    version: NonEmptyStr
    commit: NonEmptyStr
    generators: list[GeneratorKind]
    input_formats: set[StructureFormat]
    output_formats: set[StructureFormat]
    optional_features: dict[NonEmptyStr, FeatureStatus]
    unavailable_reasons: list[NonEmptyStr]


class StructureRequest(StrictContract):
    request_id: NonEmptyStr
    generator: GeneratorKind
    input_refs: Annotated[list[NonEmptyStr], Field(min_length=1)]
    parameters: dict[NonEmptyStr, JsonValue]
    formats: Annotated[set[StructureFormat], Field(min_length=1)]
    seed: Annotated[int, Field(ge=0, le=4_294_967_295)]
    max_structures: Annotated[int, Field(ge=1, le=100)]
    max_atoms: Annotated[int, Field(ge=1, le=1_000_000)]
    viewer: bool
    lammps_type_map: dict[Annotated[int, Field(ge=1)], NonEmptyStr] | None = None

    @field_serializer("formats", when_used="json")
    def sorted_formats(self, values: set[StructureFormat]) -> list[str]:
        return sorted(values)

    @field_validator("input_refs")
    @classmethod
    def require_logical_input_refs(cls, values: list[str]) -> list[str]:
        for value in values:
            path_text = value.split("#", maxsplit=1)[0]
            path = Path(path_text)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("input_refs must be project-relative artifact references")
        return values


class ArtifactRef(StrictContract):
    artifact_id: NonEmptyStr
    ref: NonEmptyStr
    format: StructureFormat
    sha256: Sha256Hex
    metadata: dict[NonEmptyStr, JsonValue]


class StructureArtifact(StrictContract):
    artifact_id: NonEmptyStr
    structure_ref: NonEmptyStr
    format: StructureFormat
    formula: NonEmptyStr
    atom_count: Annotated[int, Field(ge=1)]
    structure_hash: Sha256Hex
    parent_hashes: list[Sha256Hex]
    actual_parameters: dict[NonEmptyStr, JsonValue]
    warnings: list[NonEmptyStr]
    manifest_ref: NonEmptyStr
    viewer_ref: NonEmptyStr | None
    metadata: dict[NonEmptyStr, JsonValue]


class CheckIssue(StrictContract):
    code: NonEmptyStr
    level: NonEmptyStr
    message: NonEmptyStr
    details: dict[NonEmptyStr, JsonValue]


class CheckReport(StrictContract):
    atom_count: Annotated[int, Field(ge=1)]
    formula: NonEmptyStr
    issues: list[CheckIssue]
    metrics: dict[NonEmptyStr, JsonValue]
    can_export: bool


class RevisionImportRequest(StrictContract):
    parent_ref: NonEmptyStr
    child_ref: NonEmptyStr
    sidecar_ref: NonEmptyStr
    output_root: NonEmptyStr


class RevisionArtifact(StrictContract):
    revision_id: Sha256Hex
    version: Annotated[int, Field(ge=2, le=2)]
    ref: NonEmptyStr
    parent_hash: Sha256Hex
    child_hash: Sha256Hex
    manifest_ref: NonEmptyStr
    manifest_hash: Sha256Hex


class TrajectoryReviewRequest(StrictContract):
    request_id: NonEmptyStr
    input_ref: NonEmptyStr
    input_format: TrajectoryInputFormat
    element_map: dict[Annotated[int, Field(ge=1)], NonEmptyStr]
    checks: Annotated[set[TrajectoryCheck], Field(min_length=1)]
    reference_ref: NonEmptyStr | None
    sampling_method: SamplingMethod
    sample_count: Annotated[int, Field(ge=1)]
    seed: Annotated[int, Field(ge=0, le=4_294_967_295)]
    output_root: NonEmptyStr

    @field_validator("input_ref", "reference_ref", "output_root")
    @classmethod
    def require_logical_refs(cls, value: str | None) -> str | None:
        if value is None:
            return None
        path_text = value.split("#", maxsplit=1)[0]
        path = Path(path_text)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("paths must be project-relative artifact references")
        return value


class ArtifactManifest(StrictContract):
    manifest_id: Sha256Hex
    request_id: NonEmptyStr
    input_ref: NonEmptyStr
    input_hash: Sha256Hex
    input_preserved: bool
    sampling_method: SamplingMethod
    original_frame_indices: list[Annotated[int, Field(ge=0)]]
    total_frames: Annotated[int, Field(ge=0)]
    clean_frames: Annotated[int, Field(ge=0)]
    anomalous_frames: Annotated[int, Field(ge=0)]
    is_complete_timeseries: bool
    clean_ref: NonEmptyStr
    anomalous_ref: NonEmptyStr
    review_ref: NonEmptyStr
    sampled_ref: NonEmptyStr
    upstream_manifest_ref: NonEmptyStr | None
    warnings: list[NonEmptyStr]

    @model_validator(mode="after")
    def validate_frame_semantics(self) -> "ArtifactManifest":
        if self.total_frames != self.clean_frames + self.anomalous_frames:
            raise ValueError("total_frames must equal clean_frames plus anomalous_frames")
        if len(self.original_frame_indices) > self.clean_frames:
            raise ValueError("selected frame count exceeds clean frame count")
        actually_complete = (
            self.sampling_method is SamplingMethod.ALL
            and self.anomalous_frames == 0
            and self.original_frame_indices == list(range(self.total_frames))
        )
        if self.is_complete_timeseries != actually_complete:
            raise ValueError("is_complete_timeseries does not match frame provenance")
        return self
