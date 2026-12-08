"""Immutable time-series and physical qualification contracts for transport."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from ..recipes.transport import TransportProperty

PositiveInt = Annotated[int, Field(strict=True, gt=0)]
PositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
NonNegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class TransportSeriesContract(StrictContract):
    replica_id: NonEmptyStr
    segment_id: NonEmptyStr
    source_hash: Sha256Hex
    initial_state_hash: Sha256Hex
    properties: Annotated[tuple[TransportProperty, ...], Field(min_length=1)]
    units: Literal["metal"] = "metal"
    current_definition: Literal["extensive", "density"] = "extensive"
    expected_samples: Annotated[int, Field(strict=True, ge=3)]
    sample_every: PositiveInt
    timestep_ps: PositiveFloat
    first_step: Annotated[int, Field(strict=True, ge=0)]
    last_step: Annotated[int, Field(strict=True, ge=0)] | None = None
    atom_count: PositiveInt

    @model_validator(mode="after")
    def unique_properties(self):
        if len(set(self.properties)) != len(self.properties):
            raise ValueError("properties must be unique")
        if self.last_step is not None:
            axis = transport_sampling_axis(self.first_step, self.last_step, self.sample_every)
            if len(axis) != self.expected_samples:
                raise ValueError("expected_samples does not match inclusive sampling axis")
        return self


def transport_sampling_axis(first_step: int, last_step: int, stride: int) -> tuple[int, ...]:
    """Return the explicitly frozen inclusive sample axis, never the MD run endpoint."""
    if type(first_step) is not int or type(last_step) is not int or type(stride) is not int:
        raise ValueError("sampling axis values must be integers")
    if first_step < 0 or stride <= 0 or last_step < first_step:
        raise ValueError("invalid inclusive sampling axis")
    return tuple(range(first_step, last_step + 1, stride))


class TransportSeries(StrictContract):
    contract: TransportSeriesContract
    times_ps: tuple[float, ...]
    heat_current: tuple[tuple[float, float, float], ...] | None
    shear_pressure: tuple[tuple[float, float, float], ...] | None
    temperature_K: tuple[float, ...]
    energy_eV: tuple[float, ...]
    volume_A3: tuple[float, ...]
    pressure_bar: tuple[float, ...]


class TransportAnalysisParameters(StrictContract):
    property_kind: TransportProperty
    replicas: PositiveInt = 5
    max_lag: PositiveInt
    window_start: PositiveInt
    window_stop: PositiveInt
    adjacent_start: PositiveInt
    adjacent_stop: PositiveInt
    absolute_tolerance_SI: NonNegativeFloat
    relative_tolerance: NonNegativeFloat
    minimum_pairs: PositiveInt
    block_length: PositiveInt
    minimum_blocks: Annotated[int, Field(strict=True, ge=2)]
    replica_absolute_tolerance_SI: NonNegativeFloat
    replica_relative_tolerance: NonNegativeFloat
    max_replica_temperature_spread_K: PositiveFloat
    target_temperature_K: PositiveFloat
    target_pressure_bar: Annotated[float, Field(allow_inf_nan=False)]
    max_temperature_deviation_K: PositiveFloat
    max_pressure_deviation_bar: PositiveFloat
    max_energy_drift_eV_per_atom_ps: PositiveFloat
    max_volume_relative_deviation: PositiveFloat
    memory_budget_bytes: PositiveInt

    @model_validator(mode="after")
    def validate_windows(self):
        if not (
            self.window_start + 2 <= self.window_stop <= self.adjacent_start
            and self.adjacent_start + 2 <= self.adjacent_stop <= self.max_lag + 1
        ):
            raise ValueError("invalid pre-registered integral windows")
        if self.block_length - self.max_lag < self.minimum_pairs:
            raise ValueError("block length leaves too few pairs at maximum lag")
        if self.absolute_tolerance_SI == 0 and self.relative_tolerance == 0:
            raise ValueError("plateau needs a positive tolerance")
        return self


class TransportQualification(StrictContract):
    source_hash: Sha256Hex
    model_hash: Sha256Hex
    recipe_hash: Sha256Hex
    fixed_cell_evidence_hash: Sha256Hex
    cell_qualified: bool
    phase_review: Literal["confirmed_applicable", "phase_changed_or_inapplicable", "unchecked"]
    reviewer: NonEmptyStr | None = None
    heat_current_evidence_hash: Sha256Hex | None = None
    heat_current_applicable: bool = False
    timestep_evidence_hash: Sha256Hex | None = None
    sampling_evidence_hash: Sha256Hex | None = None

    @model_validator(mode="after")
    def bind_manual_review(self):
        if self.phase_review != "unchecked" and self.reviewer is None:
            raise ValueError("manual review requires reviewer identity")
        if self.heat_current_applicable and self.heat_current_evidence_hash is None:
            raise ValueError("heat-current applicability requires bound evidence")
        return self
