"""LAMMPS transport sampling; existing MD equilibration remains reusable."""

from __future__ import annotations

import re

from ..potentials.dp import DPModelBinding
from .render import SimulationStatePoint, render_common_lammps


def safe_input_path(path: str) -> str:
    if (
        not re.fullmatch(r"[A-Za-z0-9_./-]+", path)
        or path.startswith("/")
        or ".." in path.split("/")
    ):
        raise ValueError("input path must be a safe relative LAMMPS token")
    return path


def render_transport_production(
    *,
    binding: DPModelBinding,
    restart_path: str,
    timestep_ps: float,
    steps: int,
    sample_every: int,
    trajectory_every: int,
    properties: tuple[str, ...],
) -> str:
    safe_input_path(restart_path)
    if not properties or not set(properties) <= {"thermal_conductivity", "shear_viscosity"}:
        raise ValueError("invalid requested transport properties")
    if len(set(properties)) != len(properties):
        raise ValueError("duplicate transport property")
    if any(
        type(value) is not int or value <= 0 for value in (steps, sample_every, trajectory_every)
    ):
        raise ValueError("steps and strides must be positive integers")
    if steps % sample_every or steps % trajectory_every:
        raise ValueError("production length must align with strides")
    if not 0 < timestep_ps <= 0.005:
        raise ValueError("invalid timestep")
    lines = [
        "units metal",
        "atom_style atomic",
        f"read_restart {restart_path}",
        "include potential.mod",
        f"timestep {timestep_ps:g}",
        "reset_timestep 0",
        "compute transport_temp all temp",
        "compute transport_pressure all pressure transport_temp",
        "thermo_style custom step temp press etotal vol",
        f"thermo {sample_every}",
        "thermo_modify norm no format float %.17g",
    ]
    fields = []
    if "thermal_conductivity" in properties:
        lines.extend(
            [
                "compute transport_ke all ke/atom",
                "compute transport_pe all pe/atom",
                "compute transport_virial all centroid/stress/atom NULL virial",
                "compute transport_heat all heat/flux transport_ke transport_pe transport_virial",
            ]
        )
        fields.extend(f"c_transport_heat[{i}]" for i in range(1, 4))
    if "shear_viscosity" in properties:
        fields.extend(f"c_transport_pressure[{i}]" for i in range(1, 7))
    lines.extend(
        [
            "variable transport_t equal temp",
            "variable transport_e equal etotal",
            "variable transport_v equal vol",
            "variable transport_p equal press",
        ]
    )
    fields.extend(["v_transport_t", "v_transport_e", "v_transport_v", "v_transport_p"])
    lines.extend(
        [
            f"fix sampling all ave/time {sample_every} 1 {sample_every} {' '.join(fields)} "
            'file transport.dat format " %.17g"',
            f"dump frames all custom {trajectory_every} production.lammpstrj "
            "id type x y z ix iy iz",
            "dump_modify frames sort id format float %.17g",
            "fix production all nve",
            f"run {steps}",
            "write_restart production.final.restart",
            'print "TRANSPORT_COMPLETE"',
        ]
    )
    return "\n".join(lines) + "\n"


def potential_input(binding: DPModelBinding, temperature_K: float, pressure_GPa: float) -> str:
    return render_common_lammps(
        binding=binding,
        state=SimulationStatePoint(
            elements=tuple(binding.type_map),
            temperature_K=temperature_K,
            pressure_GPa=pressure_GPa,
        ),
    ).potential_mod
