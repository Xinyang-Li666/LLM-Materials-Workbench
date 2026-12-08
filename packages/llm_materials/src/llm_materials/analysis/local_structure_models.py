"""Small reproducibility contracts, independent of the optional OVITO runtime."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from ..contracts.common import NonEmptyStr, StrictContract

Index = Annotated[int, Field(ge=0, strict=True)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class FrameSelection(StrictContract):
    indices: Annotated[tuple[Index, ...], Field(min_length=1)]
    plan_ref: NonEmptyStr
    reason: NonEmptyStr

    @model_validator(mode="after")
    def unique_indices(self) -> Self:
        if len(set(self.indices)) != len(self.indices):
            raise ValueError("frame indices must be unique")
        return self


class ReferenceNeighbors(StrictContract):
    mode: Literal["cutoff", "fixed_reference_count"] = "cutoff"
    cutoff: Positive | None = None
    by_sublattice: dict[str, Positive] = Field(default_factory=dict)
    count: Annotated[int, Field(ge=3, le=63)] | None = None

    @model_validator(mode="after")
    def valid_mode(self) -> Self:
        if self.mode == "cutoff":
            if (self.cutoff is None and not self.by_sublattice) or self.count is not None:
                raise ValueError("cutoff neighbors need a radius, not count")
        elif self.count is None or self.cutoff is not None or self.by_sublattice:
            raise ValueError("fixed_reference_count needs only count")
        return self


class LocalStressSource(StrictContract):
    kind: Literal["lammps_stress_volume", "normalized_stress", "configurational_virial"]
    unit: Literal["bar*angstrom^3", "eV", "GPa", "bar", "Pa"]
    contribution: Literal["virial", "total"]
    columns: Annotated[tuple[NonEmptyStr, ...], Field(min_length=6, max_length=9)]
    order: tuple[str, ...] = ("xx", "yy", "zz", "xy", "xz", "yz")
    sign: Literal["tension_positive", "compression_positive"] = "tension_positive"
    volume_column: NonEmptyStr | None = None

    @model_validator(mode="after")
    def compatible(self) -> Self:
        names = {"xx", "yy", "zz", "xy", "xz", "yz", "yx", "zx", "zy"}
        if len(self.columns) not in (6, 9) or len(self.order) != len(self.columns):
            raise ValueError("stress columns and order must have six or nine entries")
        if len(set(self.order)) != len(self.order) or not set(self.order) <= names:
            raise ValueError("invalid stress component order")
        if not {"xx", "yy", "zz", "xy", "xz", "yz"} <= set(self.order):
            raise ValueError("six independent stress components are required")
        if self.kind == "normalized_stress" and self.unit not in {"GPa", "bar", "Pa"}:
            raise ValueError("normalized stress requires pressure units")
        if self.kind != "normalized_stress" and self.unit not in {"eV", "bar*angstrom^3"}:
            raise ValueError("virial/stress-volume requires energy units")
        if self.kind == "configurational_virial" and self.contribution != "virial":
            raise ValueError("configurational virial cannot include kinetic contribution")
        return self


class LocalStructureAnalysisParameters(StrictContract):
    current_ref: NonEmptyStr
    analyses: Annotated[tuple[Literal["stress", "strain"], ...], Field(min_length=1)]
    condition: Literal["static", "finite_temperature"] = "static"
    temperature_K: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    reference_temperature_K: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    reference_ref: NonEmptyStr | None = None
    reference_frame: Index | None = None
    reference_kind: Literal["static_parent", "same_temperature_parent"] | None = None
    mapping_ref: NonEmptyStr | None = None
    strain_views: tuple[Literal["total", "internal"], ...] = ()
    neighbors: ReferenceNeighbors | None = None
    frames: FrameSelection
    type_map: dict[int, NonEmptyStr]
    stress_source: LocalStressSource | None = None
    stress_contribution: Literal["virial", "total"] = "virial"
    volume_method: Literal["voronoi", "provided"] = "voronoi"
    timestep_ps: Positive | None = None
    quantiles: tuple[Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)], ...] = (
        0.01,
        0.5,
        0.99,
    )
    temporal_weighting: Literal["equal_selected_frames"] = "equal_selected_frames"

    @model_validator(mode="after")
    def required_information(self) -> Self:
        if len(set(self.analyses)) != len(self.analyses):
            raise ValueError("analyses must be unique")
        if not self.type_map:
            raise ValueError("explicit type_map is required")
        if "strain" in self.analyses and (
            self.reference_ref is None
            or self.reference_frame is None
            or self.reference_kind is None
            or self.neighbors is None
            or not self.strain_views
        ):
            raise ValueError("strain needs explicit reference, frame, kind, views and neighbors")
        if len(set(self.strain_views)) != len(self.strain_views):
            raise ValueError("strain views must be unique")
        if self.stress_source and self.stress_source.contribution != self.stress_contribution:
            raise ValueError("stress contribution differs from the actual source contribution")
        if self.reference_kind == "same_temperature_parent" and (
            self.temperature_K is None or self.reference_temperature_K != self.temperature_K
        ):
            raise ValueError("same-temperature reference needs explicit matching temperatures")
        return self
