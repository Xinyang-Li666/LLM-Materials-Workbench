"""Versioned zero-temperature finite-strain elastic recipe generation."""

from __future__ import annotations

import math
import re
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, field_validator, model_validator

from ..contracts.common import NonEmptyStr, StrictContract
from ..potentials.dp import DPModelBinding
from .base import ElasticRecipeCard
from .render import (
    CommonLammpsSettings,
    SimulationStatePoint,
    render_common_lammps,
    render_lammps_initialization,
    render_lammps_runtime_controls,
)

BAR_TO_GPA = 1.0e-4


class VoigtMode(StrEnum):
    XX = "xx"
    YY = "yy"
    ZZ = "zz"
    YZ = "yz"
    XZ = "xz"
    XY = "xy"


class InternalRelaxation(StrEnum):
    RELAXED_ION = "relaxed_ion"
    CLAMPED_ION = "clamped_ion"


class ElasticCellGeometry(StrEnum):
    ORTHOGONAL = "orthogonal"
    TRICLINIC = "triclinic"


class ElasticParameters(StrictContract):
    """Approved controls for the finite-strain stress method."""

    strain_magnitudes: Annotated[tuple[float, ...], Field(min_length=1)] = (0.005, 0.01)
    internal_relaxation: InternalRelaxation = InternalRelaxation.RELAXED_ION
    cell_geometry: ElasticCellGeometry = ElasticCellGeometry.ORTHOGONAL
    energy_tolerance: Annotated[float, Field(ge=0)] = 0.0
    force_tolerance_eV_per_A: Annotated[float, Field(gt=0)] = 1.0e-10
    max_iterations: Annotated[int, Field(gt=0)] = 1000
    max_evaluations: Annotated[int, Field(gt=0)] = 10000
    external_pressure_GPa: float | None = None
    stability_correction: NonEmptyStr | None = None

    @field_validator("strain_magnitudes")
    @classmethod
    def validate_strains(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        if any(not math.isfinite(value) or value <= 0 or value > 0.02 for value in values):
            raise ValueError("strain magnitudes must be finite and in (0, 0.02]")
        if len(values) != len(set(values)):
            raise ValueError("strain magnitudes must be unique")
        return tuple(sorted(values))

    @field_validator("external_pressure_GPa")
    @classmethod
    def validate_external_pressure(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("external pressure must be finite")
        return value


class ElasticAnalysisContract(StrictContract):
    voigt_order: tuple[NonEmptyStr, ...]
    shear_convention: NonEmptyStr
    pressure_to_stress_sign: int
    bar_to_GPa: float
    subtract_reference_stress: bool
    fit_equation: NonEmptyStr
    output_tensors: tuple[NonEmptyStr, ...]
    stability_assessment_allowed: bool
    stability_correction: NonEmptyStr | None
    stability_block_reason: NonEmptyStr | None

    @model_validator(mode="after")
    def require_reason_when_stability_is_blocked(self) -> ElasticAnalysisContract:
        if not self.stability_assessment_allowed and self.stability_block_reason is None:
            raise ValueError("blocked stability assessment requires a reason")
        return self


class ElasticReferenceInput(StrictContract):
    input_text: NonEmptyStr
    potential_mod: NonEmptyStr
    expected_outputs: tuple[NonEmptyStr, ...]


StrainTensor = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]
CellMatrix = StrainTensor


class GeometryCheck(StrictContract):
    passed: bool
    actual_tensor: StrainTensor
    failed_components: tuple[NonEmptyStr, ...]
    tolerance: float
    max_component_error: float


class ElasticOutputGeometry(StrictContract):
    status: Literal["valid", "input_invalid", "needs_validation"]
    check: GeometryCheck | None
    artifact_hash: str | None
    reason: NonEmptyStr


class ElasticTaskInput(StrictContract):
    task_id: NonEmptyStr
    mode: VoigtMode
    engineering_strain: float
    strain_tensor: StrainTensor
    internal_relaxation: InternalRelaxation
    input_text: NonEmptyStr
    potential_mod: NonEmptyStr
    expected_outputs: tuple[NonEmptyStr, ...]


class ElasticInputBundle(StrictContract):
    reference_input: ElasticReferenceInput
    tasks: tuple[ElasticTaskInput, ...]
    analysis_contract: ElasticAnalysisContract
    required_capabilities: tuple[NonEmptyStr, ...]


def pressure_bar_to_stress_gpa(pressure_bar: float) -> float:
    """Convert the LAMMPS pressure sign convention in metal units to stress."""
    return -pressure_bar * BAR_TO_GPA


def build_elastic_inputs(
    *,
    binding: DPModelBinding,
    state: SimulationStatePoint,
    parameters: ElasticParameters | None = None,
) -> ElasticInputBundle:
    """Create one equilibrium reference and 6×signed-strain independent inputs."""
    config = parameters or ElasticParameters()
    required_model_outputs = {"energy", "force", "virial"}
    missing_outputs = sorted(required_model_outputs - set(binding.supported_computes))
    if missing_outputs:
        raise ValueError(f"elastic recipe requires missing model outputs: {missing_outputs}")
    pressure = _resolve_pressure(config, state)
    binding.validate_elements(state.elements)
    binding.validate_state(temperature_K=state.temperature_K, pressure_GPa=pressure)

    potential_mod = render_common_lammps(binding=binding, state=state).potential_mod
    reference = _build_reference_input(config, pressure, potential_mod)
    tasks = tuple(
        _build_task(binding, state, config, mode, signed_strain, potential_mod)
        for mode in VoigtMode
        for magnitude in config.strain_magnitudes
        for signed_strain in (-magnitude, magnitude)
    )

    nonzero_pressure = not math.isclose(pressure, 0.0, abs_tol=1.0e-12)
    stability_allowed = not nonzero_pressure or config.stability_correction is not None
    reason = None
    if not stability_allowed:
        reason = "nonzero external pressure requires an approved stress correction criterion"
    analysis = ElasticAnalysisContract(
        voigt_order=tuple(mode.value for mode in VoigtMode),
        shear_convention="engineering",
        pressure_to_stress_sign=-1,
        bar_to_GPa=BAR_TO_GPA,
        subtract_reference_stress=True,
        fit_equation="delta_sigma = C epsilon",
        output_tensors=("raw", "symmetrized"),
        stability_assessment_allowed=stability_allowed,
        stability_correction=config.stability_correction,
        stability_block_reason=reason,
    )
    return ElasticInputBundle(
        reference_input=reference,
        tasks=tasks,
        analysis_contract=analysis,
        required_capabilities=(
            "lammps:change_box/remap",
            "lammps:minimize",
            "deepmd:energy-force-virial",
        ),
    )


def _resolve_pressure(config: ElasticParameters, state: SimulationStatePoint) -> float:
    pressure = state.pressure_GPa
    if config.external_pressure_GPa is not None:
        if not math.isclose(config.external_pressure_GPa, pressure, abs_tol=1.0e-12):
            raise ValueError("elastic parameter pressure must match the simulation state point")
        pressure = config.external_pressure_GPa
    return pressure


def _build_reference_input(
    config: ElasticParameters, pressure_GPa: float, potential_mod: str
) -> ElasticReferenceInput:
    settings = CommonLammpsSettings(structure_file="structure.data")
    pressure_bar = pressure_GPa / BAR_TO_GPA
    relax_style = "tri" if config.cell_geometry is ElasticCellGeometry.TRICLINIC else "aniso"
    lines = render_lammps_initialization(settings).splitlines()
    lines.extend(
        [
            "thermo 100",
            "thermo_style custom step pe press pxx pyy pzz pxy pxz pyz vol",
            f"fix cell_relax all box/relax {relax_style} {pressure_bar:g}",
            "min_style cg",
            "min_modify dmax 0.01 line quadratic",
            _minimize_command(config),
            "unfix cell_relax",
            *_stress_output_lines("reference-stress-bar.dat"),
            "write_data equilibrium.data",
            "write_restart reference.restart",
        ]
    )
    return ElasticReferenceInput(
        input_text="\n".join(lines),
        potential_mod=potential_mod,
        expected_outputs=(
            "log.lammps",
            "equilibrium.data",
            "reference-stress-bar.dat",
            "reference.restart",
        ),
    )


def _build_task(
    binding: DPModelBinding,
    state: SimulationStatePoint,
    config: ElasticParameters,
    mode: VoigtMode,
    strain: float,
    potential_mod: str,
) -> ElasticTaskInput:
    suffix = f"{'p' if strain > 0 else 'm'}{abs(strain):.4f}".replace(".", "p")
    settings = CommonLammpsSettings(
        structure_file="equilibrium.data",
        restart_prefix="elastic-restart",
        trajectory_file="elastic.lammpstrj",
    )
    binding.validate_state(
        temperature_K=state.temperature_K,
        pressure_GPa=state.pressure_GPa,
    )
    lines = render_lammps_initialization(settings).splitlines()
    lines.extend(_deformation_lines(mode, strain, config.cell_geometry))
    lines.append("write_data deformed.data")
    lines.extend(render_lammps_runtime_controls(settings).splitlines())
    if config.internal_relaxation is InternalRelaxation.RELAXED_ION:
        lines.extend(
            [
                "min_style cg",
                "min_modify dmax 0.01 line quadratic",
                _minimize_command(config),
            ]
        )
    else:
        lines.append("run 0 post no")
    lines.extend(_stress_output_lines("stress-bar.dat"))
    lines.append("write_restart final.restart")
    return ElasticTaskInput(
        task_id=f"elastic-{mode.value}-{suffix}",
        mode=mode,
        engineering_strain=strain,
        strain_tensor=_strain_tensor(mode, strain),
        internal_relaxation=config.internal_relaxation,
        input_text="\n".join(lines),
        potential_mod=potential_mod,
        expected_outputs=(
            "log.lammps",
            "deformed.data",
            "stress-bar.dat",
            "final.restart",
            "elastic.lammpstrj",
        ),
    )


def _deformation_lines(
    mode: VoigtMode, strain: float, geometry: ElasticCellGeometry
) -> list[str]:
    length = {
        VoigtMode.XX: "lx",
        VoigtMode.YY: "ly",
        VoigtMode.ZZ: "lz",
        VoigtMode.YZ: "lz",
        VoigtMode.XZ: "lz",
        VoigtMode.XY: "ly",
    }[mode]
    lines = [
        f"variable strain equal {strain:g}",
        f"variable delta equal v_strain*{length}",
    ]
    if geometry is ElasticCellGeometry.ORTHOGONAL and mode in {
        VoigtMode.YZ,
        VoigtMode.XZ,
        VoigtMode.XY,
    }:
        lines.append("change_box all triclinic")

    if mode is VoigtMode.XX and geometry is ElasticCellGeometry.TRICLINIC:
        lines.extend(
            [
                "variable deltaxy equal v_strain*xy",
                "variable deltaxz equal v_strain*xz",
                (
                    "change_box all x delta 0 ${delta} xy delta ${deltaxy} "
                    "xz delta ${deltaxz} remap units box"
                ),
            ]
        )
    elif mode is VoigtMode.YY and geometry is ElasticCellGeometry.TRICLINIC:
        lines.extend(
            [
                "variable deltayz equal v_strain*yz",
                "change_box all y delta 0 ${delta} yz delta ${deltayz} remap units box",
            ]
        )
    elif mode is VoigtMode.XY and geometry is ElasticCellGeometry.TRICLINIC:
        lines.extend(
            [
                "variable deltaxz equal v_strain*yz",
                "change_box all xy delta ${delta} xz delta ${deltaxz} remap units box",
            ]
        )
    elif mode in {VoigtMode.XX, VoigtMode.YY, VoigtMode.ZZ}:
        lines.append(f"change_box all {mode.value[0]} delta 0 ${{delta}} remap units box")
    else:
        lines.append(f"change_box all {mode.value} delta ${{delta}} remap units box")
    return lines


def _minimize_command(config: ElasticParameters) -> str:
    return (
        f"minimize {config.energy_tolerance:g} {config.force_tolerance_eV_per_A:g} "
        f"{config.max_iterations} {config.max_evaluations}"
    )


def _stress_output_lines(filename: str) -> list[str]:
    names = ("pxx", "pyy", "pzz", "pyz", "pxz", "pxy")
    lines = [f"variable {name}_now equal {name}" for name in names]
    values = " ".join(f"${{{name}_now}}" for name in names)
    lines.append(f'print "{values}" file {filename} screen no')
    return lines


def _strain_tensor(mode: VoigtMode, engineering_strain: float) -> StrainTensor:
    tensor = [[0.0, 0.0, 0.0] for _ in range(3)]
    if mode is VoigtMode.XX:
        tensor[0][0] = engineering_strain
    elif mode is VoigtMode.YY:
        tensor[1][1] = engineering_strain
    elif mode is VoigtMode.ZZ:
        tensor[2][2] = engineering_strain
    else:
        row, column = {
            VoigtMode.YZ: (1, 2),
            VoigtMode.XZ: (0, 2),
            VoigtMode.XY: (0, 1),
        }[mode]
        tensor[row][column] = engineering_strain / 2.0
        tensor[column][row] = engineering_strain / 2.0
    return tuple(tuple(row) for row in tensor)  # type: ignore[return-value]


def validate_elastic_cell_change(
    reference_cell: CellMatrix,
    deformed_cell: CellMatrix,
    target_tensor: StrainTensor,
    *,
    relative_tolerance: float = 1.0e-3,
    absolute_tolerance: float = 1.0e-8,
) -> GeometryCheck:
    """Compare the engineering strain from LAMMPS upper-triangular cell matrices."""
    reference = np.asarray(reference_cell, dtype=float)
    deformed = np.asarray(deformed_cell, dtype=float)
    target = np.asarray(target_tensor, dtype=float)
    if any(array.shape != (3, 3) or not np.isfinite(array).all()
           for array in (reference, deformed, target)):
        raise ValueError("elastic cell and target tensor must be finite 3x3 matrices")
    if relative_tolerance < 0 or absolute_tolerance < 0:
        raise ValueError("geometry tolerances must be nonnegative")
    if np.linalg.det(reference) <= 0 or np.linalg.det(deformed) <= 0:
        raise ValueError("elastic cell volumes must be positive")
    deformation = deformed @ np.linalg.inv(reference)
    actual = 0.5 * (deformation + deformation.T) - np.eye(3)
    tolerance = max(
        absolute_tolerance,
        relative_tolerance * float(np.max(np.abs(target))),
    )
    names = {
        (0, 0): "xx", (1, 1): "yy", (2, 2): "zz",
        (1, 2): "yz", (0, 2): "xz", (0, 1): "xy",
    }
    failed = tuple(
        name
        for (row, column), name in names.items()
        if abs(actual[row, column] - target[row, column]) > tolerance
    )
    return GeometryCheck(
        passed=not failed,
        actual_tensor=tuple(
            tuple(float(value) for value in row) for row in actual
        ),
        failed_components=failed,
        tolerance=tolerance,
        max_component_error=float(np.max(np.abs(actual - target))),
    )


def validate_elastic_input_geometry(
    reference_cell: CellMatrix,
    task: ElasticTaskInput,
) -> GeometryCheck:
    """Evaluate this method card's bounded change_box commands before submission."""
    cell = np.asarray(reference_cell, dtype=float).copy()
    if cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise ValueError("reference cell must be a finite 3x3 matrix")
    variables: dict[str, float] = {}
    indices = {
        "x": (0, 0), "y": (1, 1), "z": (2, 2),
        "xy": (0, 1), "xz": (0, 2), "yz": (1, 2),
    }
    original = dict(zip(("lx", "ly", "lz", "xy", "xz", "yz"),
                        (cell[0, 0], cell[1, 1], cell[2, 2],
                         cell[0, 1], cell[0, 2], cell[1, 2]), strict=True))
    changes = 0
    for line in task.input_text.splitlines():
        if line.startswith("variable "):
            parts = line.split()
            if len(parts) != 4 or parts[2] != "equal":
                continue
            expression = parts[3]
            if expression.startswith("v_strain*"):
                dimension = expression.removeprefix("v_strain*")
                if dimension not in original or "strain" not in variables:
                    raise ValueError("unsupported elastic deformation variable")
                variables[parts[1]] = variables["strain"] * float(original[dimension])
            elif parts[1] == "strain":
                variables["strain"] = float(expression)
        elif line.startswith("change_box all "):
            parts = line.split()[2:]
            if parts == ["triclinic"]:
                continue
            index = 0
            while index < len(parts) and parts[index] != "remap":
                component = parts[index]
                if component not in indices or parts[index + 1] != "delta":
                    raise ValueError("unsupported elastic change_box command")
                offset = index + 2
                if component in {"x", "y", "z"}:
                    if parts[offset] != "0":
                        raise ValueError("unsupported elastic box lower-bound change")
                    offset += 1
                match = re.fullmatch(r"\$\{([a-z]+)\}", parts[offset])
                if match is None or match.group(1) not in variables:
                    raise ValueError("unresolved elastic change_box variable")
                row, column = indices[component]
                cell[row, column] += variables[match.group(1)]
                index = offset + 1
            if parts[index:] != ["remap", "units", "box"]:
                raise ValueError("unsupported elastic change_box suffix")
            changes += 1
    if changes != 1:
        raise ValueError("elastic input must contain exactly one deformation command")
    deformed = tuple(tuple(float(value) for value in row) for row in cell)
    return validate_elastic_cell_change(
        reference_cell, deformed, task.strain_tensor
    )


def read_lammps_data_cell(path: Path) -> CellMatrix:
    """Read only the box header from a LAMMPS data file."""
    values: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("#", maxsplit=1)[0].split()
        if len(parts) == 4 and parts[2:] in (
            ["xlo", "xhi"], ["ylo", "yhi"], ["zlo", "zhi"]
        ):
            axis = parts[2][0]
            values[f"l{axis}"] = float(parts[1]) - float(parts[0])
        elif len(parts) == 6 and parts[3:] == ["xy", "xz", "yz"]:
            values.update(
                xy=float(parts[0]), xz=float(parts[1]), yz=float(parts[2])
            )
    if not {"lx", "ly", "lz"} <= set(values):
        raise ValueError("LAMMPS data has no complete cell bounds")
    if any(not math.isfinite(value) for value in values.values()):
        raise ValueError("LAMMPS data cell contains nonfinite values")
    return (
        (values["lx"], values.get("xy", 0.0), values.get("xz", 0.0)),
        (0.0, values["ly"], values.get("yz", 0.0)),
        (0.0, 0.0, values["lz"]),
    )


def assess_elastic_output_geometry(
    reference_cell: CellMatrix,
    task: ElasticTaskInput,
    deformed_data_path: Path,
) -> ElasticOutputGeometry:
    if not deformed_data_path.is_file():
        return ElasticOutputGeometry(
            status="needs_validation",
            check=None,
            artifact_hash=None,
            reason="deformed LAMMPS data is missing",
        )
    try:
        content = deformed_data_path.read_bytes()
        actual_cell = read_lammps_data_cell(deformed_data_path)
        check = validate_elastic_cell_change(
            reference_cell, actual_cell, task.strain_tensor
        )
    except (OSError, UnicodeError, ValueError) as exc:
        return ElasticOutputGeometry(
            status="needs_validation",
            check=None,
            artifact_hash=None,
            reason=f"deformed LAMMPS cell could not be validated: {type(exc).__name__}",
        )
    return ElasticOutputGeometry(
        status="valid" if check.passed else "input_invalid",
        check=check,
        artifact_hash=sha256(content).hexdigest(),
        reason=(
            "actual LAMMPS cell matches the approved strain"
            if check.passed
            else "actual LAMMPS cell contains unapproved strain components"
        ),
    )


def build_elastic_recipe_card(parameters: ElasticParameters) -> ElasticRecipeCard:
    """Create the immutable method card paired with generated elastic inputs."""
    return ElasticRecipeCard.create(
        recipe_id="elastic-finite-strain-dp",
        recipe_version=2,
        property_kind="elastic",
        applicability={
            "material_systems": ["periodic crystalline solids"],
            "structure_types": ["bulk orthogonal", "bulk triclinic"],
            "temperature_range_K": {"minimum": 0.0, "maximum": 0.0},
            "pressure_range_GPa": {"minimum": -100.0, "maximum": 100.0},
            "required_model_properties": ["energy", "force", "virial"],
        },
        evidence_refs=[
            "https://docs.lammps.org/change_box.html",
            "https://github.com/lammps/lammps/tree/develop/examples/ELASTIC",
            "design://llm-materials-computation/9.1",
        ],
        parameter_schema={
            "strain_magnitudes": {
                "kind": "array",
                "unit": None,
                "description": "Positive engineering-strain magnitudes",
            },
            "internal_relaxation": {
                "kind": "string",
                "unit": None,
                "description": "relaxed-ion or clamped-ion convention",
            },
            "cell_geometry": {
                "kind": "string",
                "unit": None,
                "description": "Input LAMMPS box geometry",
            },
            "force_tolerance": {
                "kind": "number",
                "unit": "eV/angstrom",
                "description": "Force convergence threshold",
            },
            "external_pressure": {
                "kind": "number",
                "unit": "GPa",
                "description": "Reference-cell relaxation pressure",
            },
            "stability_correction": {
                "kind": "string",
                "unit": None,
                "description": "Approved nonzero-pressure stability criterion or none",
            },
        },
        parameter_values={
            "strain_magnitudes": list(parameters.strain_magnitudes),
            "internal_relaxation": parameters.internal_relaxation.value,
            "cell_geometry": parameters.cell_geometry.value,
            "force_tolerance": parameters.force_tolerance_eV_per_A,
            "external_pressure": parameters.external_pressure_GPa or 0.0,
            "stability_correction": parameters.stability_correction or "none",
        },
        adjustable_ranges={
            "force_tolerance": {"minimum": 1.0e-14, "maximum": 1.0e-2},
            "external_pressure": {"minimum": -100.0, "maximum": 100.0},
        },
        stages=[
            {
                "stage_id": "reference-relaxation",
                "purpose": "Relax equilibrium cell and record residual pressure tensor",
                "ensemble": "zero-temperature-minimization",
                "parameters": {"cell_degrees_of_freedom": "geometry-specific"},
                "expected_outputs": ["equilibrium.data", "reference-stress-bar.dat"],
            },
            {
                "stage_id": "finite-strain-stress",
                "purpose": "Apply 24 signed finite strains and collect stress tensors",
                "ensemble": parameters.internal_relaxation.value,
                "parameters": {"deformed_cell": "fixed"},
                "expected_outputs": ["stress-bar.dat", "final.restart"],
            },
        ],
        expected_outputs=[
            {
                "path": "reference-stress-bar.dat",
                "artifact_kind": "reference-stress",
                "required": True,
                "unit": "bar",
            },
            {
                "path": "*/stress-bar.dat",
                "artifact_kind": "strained-stress",
                "required": True,
                "unit": "bar",
            },
        ],
        validation_rules=[
            {
                "rule_id": "complete-strain-grid",
                "severity": "error",
                "description": "All six modes and signed magnitudes must be present",
            },
            {
                "rule_id": "fixed-deformed-cell",
                "severity": "error",
                "description": "Cell relaxation is forbidden after applying strain",
            },
            {
                "rule_id": "finite-stress",
                "severity": "error",
                "description": "All six pressure components must be finite",
            },
        ],
        analysis_contract={
            "fit_equation": "delta_sigma = C epsilon",
            "voigt_order": ["xx", "yy", "zz", "yz", "xz", "xy"],
            "shear_convention": "engineering",
            "pressure_to_stress": "stress_GPa = -pressure_bar * 1e-4",
            "subtract_reference_stress": True,
            "output_tensors": ["raw", "symmetrized"],
        },
        recovery_rules=[
            {
                "failure_code": "missing-task",
                "action": "resubmit_only_the_missing_signed_strain_task",
                "max_applications": 1,
            },
            {
                "failure_code": "nonlinear-response",
                "action": "request_approval_for_additional_0.0025_strains",
                "max_applications": 1,
            },
        ],
        stop_conditions=[
            "non-finite energy, force or virial",
            "model usage boundary exceeded",
            "deformed-cell force convergence not reached",
        ],
    )
