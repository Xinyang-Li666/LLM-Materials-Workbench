"""Render shared, property-independent LAMMPS input blocks."""

from __future__ import annotations

import math
import re
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from ..contracts.common import NonEmptyStr, StrictContract
from ..potentials.dp import DPModelBinding

_BOUNDARY_TOKEN = re.compile(r"^(?:p|[fsm]{1,2})$")


class SimulationStatePoint(StrictContract):
    """State and elements that must stay inside the model usage boundary."""

    elements: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    temperature_K: float
    pressure_GPa: float

    @model_validator(mode="after")
    def require_finite_unique_state(self) -> SimulationStatePoint:
        if len(set(self.elements)) != len(self.elements):
            raise ValueError("state-point elements must be unique")
        if not math.isfinite(self.temperature_K) or not math.isfinite(self.pressure_GPa):
            raise ValueError("temperature and pressure must be finite")
        return self


class CommonLammpsSettings(StrictContract):
    """Safe common controls shared by generated LAMMPS recipes."""

    units: Literal["metal"] = "metal"
    dimension: Literal[3] = 3
    boundary: tuple[NonEmptyStr, NonEmptyStr, NonEmptyStr] = ("p", "p", "p")
    atom_style: Literal["atomic"] = "atomic"
    structure_file: NonEmptyStr = "structure.data"
    potential_include: NonEmptyStr = "potential.mod"
    restart_every: Annotated[int, Field(gt=0)] = 5000
    thermo_every: Annotated[int, Field(gt=0)] = 100
    dump_every: Annotated[int, Field(gt=0)] = 200
    restart_prefix: NonEmptyStr = "restart"
    trajectory_file: NonEmptyStr = "trajectory.lammpstrj"

    @field_validator("boundary")
    @classmethod
    def validate_boundary_tokens(
        cls, value: tuple[str, str, str]
    ) -> tuple[str, str, str]:
        if any(_BOUNDARY_TOKEN.fullmatch(token) is None for token in value):
            raise ValueError("boundary values must use valid LAMMPS p/f/s/m tokens")
        return value

    @field_validator(
        "structure_file", "potential_include", "restart_prefix", "trajectory_file"
    )
    @classmethod
    def reject_unsafe_paths(cls, value: str) -> str:
        if value.startswith(("/", "\\")) or ".." in value.replace("\\", "/").split("/"):
            raise ValueError("generated input paths must remain in the task directory")
        return value


class RenderedCommonInput(StrictContract):
    """Common LAMMPS files plus machine-checkable runtime expectations."""

    main_input: NonEmptyStr
    potential_mod: NonEmptyStr
    required_capabilities: tuple[NonEmptyStr, ...]
    expected_outputs: tuple[NonEmptyStr, ...]


def render_common_lammps(
    *,
    binding: DPModelBinding,
    state: SimulationStatePoint,
    settings: CommonLammpsSettings | None = None,
) -> RenderedCommonInput:
    """Render common input without embedding executable or scheduler commands."""
    controls = settings or CommonLammpsSettings()
    binding.validate_elements(state.elements)
    binding.validate_state(
        temperature_K=state.temperature_K,
        pressure_GPa=state.pressure_GPa,
    )

    potential_lines = [
        f"mass {binding.lammps_type_ids[element]} {binding.atomic_masses[element]:g}"
        for element in binding.type_map
    ]
    potential_lines.extend(
        [
            f"pair_style {binding.pair_style}",
            f"pair_coeff {binding.pair_coeff}",
        ]
    )

    main_lines = render_lammps_initialization(controls).splitlines()
    main_lines.extend(render_lammps_runtime_controls(controls).splitlines())
    return RenderedCommonInput(
        main_input="\n".join(main_lines),
        potential_mod="\n".join(potential_lines),
        required_capabilities=(
            "lammps:pair_style/deepmd",
            "deepmd:model-loading",
            "lammps:restart",
            "lammps:dump/custom-unwrapped",
        ),
        expected_outputs=(
            "log.lammps",
            f"{controls.restart_prefix}.1",
            f"{controls.restart_prefix}.2",
            controls.trajectory_file,
        ),
    )


def render_lammps_initialization(settings: CommonLammpsSettings) -> str:
    """Render commands that must precede any box transformation."""
    boundary = " ".join(settings.boundary)
    return "\n".join(
        [
            f"units {settings.units}",
            f"dimension {settings.dimension}",
            f"boundary {boundary}",
            f"atom_style {settings.atom_style}",
            f"read_data {settings.structure_file}",
            f"include {settings.potential_include}",
        ]
    )


def render_lammps_runtime_controls(settings: CommonLammpsSettings) -> str:
    """Render restart, thermo and dump controls after box setup is final."""
    return "\n".join(
        [
            (
                f"restart {settings.restart_every} {settings.restart_prefix}.1 "
                f"{settings.restart_prefix}.2"
            ),
            f"thermo {settings.thermo_every}",
            "thermo_style custom step temp pe ke etotal press pxx pyy pzz pxy pxz pyz vol",
            (
                f"dump trajectory all custom {settings.dump_every} {settings.trajectory_file} "
                "id type xu yu zu vx vy vz"
            ),
            "dump_modify trajectory sort id",
        ]
    )
