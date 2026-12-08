"""Versioned fixed-cell molecular dynamics recipes for atomic self-diffusion."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_validator

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from ..potentials.dp import DPModelBinding
from .base import DiffusionRecipeCard
from .elastic import CellMatrix
from .render import SimulationStatePoint, render_common_lammps


class DiffusionProtocol(StrEnum):
    STAGED_NVE = "staged_nve"
    STAGED_NVT = "staged_nvt"


class DiffusionParameters(StrictContract):
    """Frozen protocol and explicit thresholds for one diffusion state point."""

    protocol: DiffusionProtocol
    temperature_K: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    pressure_GPa: Annotated[float, Field(allow_inf_nan=False)]
    timestep_ps: Annotated[float, Field(gt=0, le=0.005, allow_inf_nan=False)]
    warmup_steps: Annotated[int, Field(gt=0)]
    npt_equilibration_steps: Annotated[int, Field(gt=0)]
    nvt_equilibration_steps: Annotated[int, Field(gt=0)]
    nve_pre_equilibration_steps: Annotated[int, Field(ge=0)]
    production_steps: Annotated[int, Field(gt=0)]
    dump_every: Annotated[int, Field(gt=0)]
    thermo_every: Annotated[int, Field(gt=0)]
    tdamp_ps: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    pdamp_ps: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    max_temperature_deviation_K: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    max_pressure_deviation_GPa: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    max_cell_relative_deviation: Annotated[float, Field(gt=0, lt=0.1, allow_inf_nan=False)]
    max_nve_energy_drift_eV_per_atom_ps: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    max_temperature_trend_K_per_ns: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    replica_seeds: Annotated[tuple[int, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_protocol(self) -> DiffusionParameters:
        if len(set(self.replica_seeds)) != len(self.replica_seeds):
            raise ValueError("replica seeds must be unique")
        if any(seed < 1 or seed > 2_147_483_647 for seed in self.replica_seeds):
            raise ValueError("replica seeds must be in LAMMPS positive integer range")
        if self.protocol is DiffusionProtocol.STAGED_NVE:
            if self.nve_pre_equilibration_steps < 1:
                raise ValueError("staged_nve requires an NVE pre-equilibration stage")
        elif self.nve_pre_equilibration_steps != 0:
            raise ValueError("staged_nvt cannot define an NVE pre-equilibration stage")
        for stage, steps in (
            ("warmup", self.warmup_steps),
            ("NPT equilibration", self.npt_equilibration_steps),
            ("NVT equilibration", self.nvt_equilibration_steps),
            ("production", self.production_steps),
        ):
            if steps % self.thermo_every:
                raise ValueError(f"{stage} steps must align with thermo output stride")
        for stage, steps in (("production", self.production_steps),):
            if steps % self.dump_every:
                raise ValueError(f"{stage} steps must align with trajectory output stride")
        return self


class ReplicaInitialState(StrictContract):
    replica_id: NonEmptyStr
    parent_artifact_hash: Sha256Hex
    position_hash: Sha256Hex
    velocity_hash: Sha256Hex
    velocity_seed: Annotated[int, Field(gt=0, le=2_147_483_647)]
    re_equilibration_steps: Annotated[int, Field(gt=0)]
    shared_initial_state: bool = False


class CellHistorySample(StrictContract):
    step: Annotated[int, Field(ge=0)]
    cell: CellMatrix
    lower_bounds_A: tuple[float, float, float]
    temperature_K: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    pressure_GPa: Annotated[float, Field(allow_inf_nan=False)]
    volume_A3: Annotated[float, Field(gt=0, allow_inf_nan=False)]

    @model_validator(mode="after")
    def validate_cell_history_geometry(self) -> CellHistorySample:
        if any(not math.isfinite(value) for value in self.lower_bounds_A):
            raise ValueError("cell lower bounds must be finite")
        matrix = np.asarray(self.cell, dtype=float)
        if np.linalg.det(matrix) <= 0:
            raise ValueError("cell history contains an invalid or flipped cell")
        if any(abs(matrix[row, column]) > 1e-10 for row, column in ((0, 1), (0, 2), (1, 2))):
            raise ValueError("cell matrix must use restricted triclinic LAMMPS representation")
        return self


class EquilibratedCellReceipt(StrictContract):
    parent_task_id: NonEmptyStr
    parent_attempt_id: NonEmptyStr
    source_hash: Sha256Hex
    window_start_step: Annotated[int, Field(ge=0)]
    window_end_step: Annotated[int, Field(gt=0)]
    mean_cell: CellMatrix
    lower_bounds_A: tuple[float, float, float]
    mean_temperature_K: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    mean_pressure_GPa: Annotated[float, Field(allow_inf_nan=False)]
    relative_cell_spread: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    qualified: bool
    failure_codes: tuple[NonEmptyStr, ...]

    @model_validator(mode="after")
    def bind_qualification(self) -> EquilibratedCellReceipt:
        if self.window_end_step <= self.window_start_step:
            raise ValueError("cell qualification window must have positive duration")
        if self.qualified == bool(self.failure_codes):
            raise ValueError("cell qualification status and failure codes disagree")
        return self


class FixedCellEquilibrationReceipt(StrictContract):
    parent_task_id: NonEmptyStr
    parent_attempt_id: NonEmptyStr
    replica_seed: Annotated[int, Field(gt=0, le=2_147_483_647)]
    source_hash: Sha256Hex
    restart_path: NonEmptyStr
    mean_cell: CellMatrix
    mean_temperature_K: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    max_cell_relative_deviation: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    temperature_trend_K_per_ns: float
    qualified: bool
    failure_codes: tuple[NonEmptyStr, ...]

    @model_validator(mode="after")
    def bind_qualification(self) -> FixedCellEquilibrationReceipt:
        if self.qualified == bool(self.failure_codes):
            raise ValueError("fixed-cell qualification status and failure codes disagree")
        if not math.isfinite(self.temperature_trend_K_per_ns):
            raise ValueError("fixed-cell temperature trend must be finite")
        return self


class ProductionQualityMetric(StrictContract):
    metric: NonEmptyStr
    observed: float
    tolerance: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    passed: bool

    @model_validator(mode="after")
    def validate_metric(self) -> ProductionQualityMetric:
        if not math.isfinite(self.observed):
            raise ValueError("production quality metric must be finite")
        if self.passed != (abs(self.observed) <= self.tolerance):
            raise ValueError("metric pass state must match its tolerance")
        return self


class ProductionQualification(StrictContract):
    protocol: DiffusionProtocol
    source_hash: Sha256Hex
    cell_max_relative_deviation: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    metrics: Annotated[tuple[ProductionQualityMetric, ...], Field(min_length=1)]
    phase_evidence_ref: NonEmptyStr | None
    qualified: bool
    failure_codes: tuple[NonEmptyStr, ...]

    @model_validator(mode="after")
    def bind_qualification(self) -> ProductionQualification:
        failed = not all(metric.passed for metric in self.metrics) or bool(self.failure_codes)
        if self.qualified == failed:
            raise ValueError("production qualification status conflicts with its evidence")
        return self


class DiffusionTaskInput(StrictContract):
    task_id: NonEmptyStr
    stage: Literal["npt_equilibration", "fixed_cell_equilibration", "production"]
    input_text: NonEmptyStr
    potential_mod: NonEmptyStr
    expected_outputs: tuple[NonEmptyStr, ...]
    depends_on: tuple[NonEmptyStr, ...] = ()
    input_files: tuple[NonEmptyStr, ...]


class DiffusionInputBundle(StrictContract):
    tasks: Annotated[tuple[DiffusionTaskInput, ...], Field(min_length=1)]
    required_capabilities: tuple[NonEmptyStr, ...]
    production_ready: bool
    cell_receipt_hash: Sha256Hex | None


def qualify_equilibrated_cell(
    samples: tuple[CellHistorySample, ...],
    *,
    parent_task_id: str,
    parent_attempt_id: str,
    source_hash: str,
    parameters: DiffusionParameters,
) -> EquilibratedCellReceipt:
    """Average one explicitly selected, consistently represented NPT window."""
    if len(samples) < 2:
        raise ValueError("cell qualification requires at least two NPT samples")
    if any(right.step <= left.step for left, right in zip(samples, samples[1:], strict=False)):
        raise ValueError("NPT samples must have strictly increasing steps")
    cells = np.asarray([sample.cell for sample in samples], dtype=float)
    if not np.isfinite(cells).all():
        raise ValueError("NPT cell history contains nonfinite values")
    determinants = np.linalg.det(cells)
    if np.any(determinants <= 0):
        raise ValueError("NPT cell history contains invalid or flipped cells")
    mean_cell = np.mean(cells, axis=0)
    if np.linalg.det(mean_cell) <= 0:
        raise ValueError("mean NPT cell has invalid geometry")
    for sample, determinant in zip(samples, determinants, strict=True):
        if not math.isclose(sample.volume_A3, float(determinant), rel_tol=1.0e-3):
            raise ValueError("NPT volume does not match the recorded cell matrix")
    lengths = np.linalg.norm(cells, axis=(1, 2))
    relative_spread = float(np.max(np.linalg.norm(cells - mean_cell, axis=(1, 2)) / lengths))
    pressures = np.asarray([sample.pressure_GPa for sample in samples])
    temperatures = np.asarray([sample.temperature_K for sample in samples])
    volumes = np.asarray([sample.volume_A3 for sample in samples])
    failures: list[str] = []
    if (
        abs(float(np.mean(temperatures)) - parameters.temperature_K)
        > parameters.max_temperature_deviation_K
    ):
        failures.append("TEMPERATURE_OUTSIDE_TOLERANCE")
    if (
        abs(float(np.mean(pressures)) - parameters.pressure_GPa)
        > parameters.max_pressure_deviation_GPa
    ):
        failures.append("PRESSURE_OUTSIDE_TOLERANCE")
    if relative_spread > parameters.max_cell_relative_deviation:
        failures.append("CELL_NOT_EQUILIBRATED")
    volume_trend = abs(
        float(np.polyfit(np.arange(len(volumes)), volumes, 1)[0] * len(volumes) / np.mean(volumes))
    )
    if volume_trend > parameters.max_cell_relative_deviation:
        failures.append("VOLUME_TREND_NOT_STABLE")
    return EquilibratedCellReceipt(
        parent_task_id=parent_task_id,
        parent_attempt_id=parent_attempt_id,
        source_hash=source_hash,
        window_start_step=samples[0].step,
        window_end_step=samples[-1].step,
        mean_cell=tuple(tuple(float(value) for value in row) for row in mean_cell),
        lower_bounds_A=tuple(
            float(value) for value in np.mean([sample.lower_bounds_A for sample in samples], axis=0)
        ),
        mean_temperature_K=float(np.mean(temperatures)),
        mean_pressure_GPa=float(np.mean(pressures)),
        relative_cell_spread=relative_spread,
        qualified=not failures,
        failure_codes=tuple(failures),
    )


def qualify_diffusion_production(
    *,
    protocol: DiffusionProtocol,
    source_hash: str,
    cell_max_relative_deviation: float,
    temperature_mean_K: float,
    pressure_mean_GPa: float,
    temperature_trend_K_per_ns: float,
    parameters: DiffusionParameters,
    nve_energy_drift_eV_per_atom_ps: float | None = None,
    nvt_damping_time_ps: float | None = None,
    phase_evidence_ref: str | None = None,
) -> ProductionQualification:
    """Separate successful dynamics from physical eligibility for MSD fitting."""
    if protocol is not parameters.protocol:
        raise ValueError("production qualification protocol differs from the frozen method card")
    metrics = [
        ProductionQualityMetric(
            metric="temperature_mean_deviation_K",
            observed=temperature_mean_K - parameters.temperature_K,
            tolerance=parameters.max_temperature_deviation_K,
            passed=abs(temperature_mean_K - parameters.temperature_K)
            <= parameters.max_temperature_deviation_K,
        ),
        ProductionQualityMetric(
            metric="pressure_mean_deviation_GPa",
            observed=pressure_mean_GPa - parameters.pressure_GPa,
            tolerance=parameters.max_pressure_deviation_GPa,
            passed=abs(pressure_mean_GPa - parameters.pressure_GPa)
            <= parameters.max_pressure_deviation_GPa,
        ),
        ProductionQualityMetric(
            metric="temperature_trend_K_per_ns",
            observed=temperature_trend_K_per_ns,
            tolerance=parameters.max_temperature_trend_K_per_ns,
            passed=abs(temperature_trend_K_per_ns) <= parameters.max_temperature_trend_K_per_ns,
        ),
        ProductionQualityMetric(
            metric="cell_relative_deviation",
            observed=cell_max_relative_deviation,
            tolerance=parameters.max_cell_relative_deviation,
            passed=cell_max_relative_deviation <= parameters.max_cell_relative_deviation,
        ),
    ]
    failures = []
    if cell_max_relative_deviation > parameters.max_cell_relative_deviation:
        failures.append("VARIABLE_CELL_PRODUCTION")
    if protocol is DiffusionProtocol.STAGED_NVE:
        if nve_energy_drift_eV_per_atom_ps is None:
            failures.append("NVE_ENERGY_DRIFT_MISSING")
        else:
            drift = nve_energy_drift_eV_per_atom_ps
            metrics.append(
                ProductionQualityMetric(
                    metric="nve_energy_drift_eV_per_atom_ps",
                    observed=drift,
                    tolerance=parameters.max_nve_energy_drift_eV_per_atom_ps,
                    passed=abs(drift) <= parameters.max_nve_energy_drift_eV_per_atom_ps,
                )
            )
    elif (
        nvt_damping_time_ps is None
        or not math.isfinite(nvt_damping_time_ps)
        or nvt_damping_time_ps <= 0
    ):
        failures.append("NVT_THERMOSTAT_IDENTITY_MISSING")
    return ProductionQualification(
        protocol=protocol,
        source_hash=source_hash,
        cell_max_relative_deviation=cell_max_relative_deviation,
        metrics=tuple(metrics),
        phase_evidence_ref=phase_evidence_ref,
        qualified=not failures and all(metric.passed for metric in metrics),
        failure_codes=tuple(failures),
    )


def qualify_fixed_cell_equilibration(
    samples: tuple[CellHistorySample, ...],
    *,
    parent_task_id: str,
    parent_attempt_id: str,
    replica_seed: int,
    source_hash: str,
    restart_path: str,
    cell_receipt: EquilibratedCellReceipt,
    parameters: DiffusionParameters,
) -> FixedCellEquilibrationReceipt:
    """Only produce a production-ready restart after NVT cell/temperature checks."""
    if not cell_receipt.qualified or len(samples) < 2:
        raise ValueError("fixed-cell equilibration requires a qualified cell and samples")
    cells = np.asarray([sample.cell for sample in samples], dtype=float)
    mean_cell = np.asarray(cell_receipt.mean_cell, dtype=float)
    denominator = float(np.linalg.norm(mean_cell))
    deviations = np.linalg.norm(cells - mean_cell, axis=(1, 2)) / denominator
    max_deviation = float(np.max(deviations))
    temperatures = np.asarray([sample.temperature_K for sample in samples])
    times_ns = (
        np.asarray([sample.step for sample in samples], dtype=float)
        * parameters.timestep_ps
        / 1000.0
    )
    trend = float(np.polyfit(times_ns, temperatures, 1)[0])
    failures = []
    if max_deviation > parameters.max_cell_relative_deviation:
        failures.append("FIXED_CELL_DRIFT")
    if (
        abs(float(np.mean(temperatures)) - parameters.temperature_K)
        > parameters.max_temperature_deviation_K
    ):
        failures.append("TEMPERATURE_OUTSIDE_TOLERANCE")
    if abs(trend) > parameters.max_temperature_trend_K_per_ns:
        failures.append("TEMPERATURE_TREND_NOT_STABLE")
    return FixedCellEquilibrationReceipt(
        parent_task_id=parent_task_id,
        parent_attempt_id=parent_attempt_id,
        replica_seed=replica_seed,
        source_hash=source_hash,
        restart_path=restart_path,
        mean_cell=cell_receipt.mean_cell,
        mean_temperature_K=float(np.mean(temperatures)),
        max_cell_relative_deviation=max_deviation,
        temperature_trend_K_per_ns=trend,
        qualified=not failures,
        failure_codes=tuple(failures),
    )


def build_diffusion_recipe_card(parameters: DiffusionParameters) -> DiffusionRecipeCard:
    """Create the immutable MSD method card for one selected production protocol."""
    protocol = parameters.protocol.value
    return DiffusionRecipeCard.create(
        recipe_id="atomic-self-diffusion-msd",
        recipe_version=1,
        property_kind="diffusion",
        applicability={
            "material_systems": ["three-dimensional periodic bulk materials"],
            "structure_types": ["orthogonal bulk", "triclinic bulk"],
            "temperature_range_K": {
                "minimum": parameters.temperature_K,
                "maximum": parameters.temperature_K,
            },
            "pressure_range_GPa": {
                "minimum": parameters.pressure_GPa,
                "maximum": parameters.pressure_GPa,
            },
            "required_model_properties": ["energy", "force"],
        },
        evidence_refs=[
            "https://docs.lammps.org/fix_nh.html",
            "https://docs.mdanalysis.org/2.10.0/documentation_pages/analysis/msd.html",
            "https://doi.org/10.33011/livecoms.1.1.6324",
            "design://llm-materials-computation/self-diffusion-v2",
        ],
        parameter_schema={
            "protocol": {
                "kind": "string",
                "unit": None,
                "description": "Frozen production protocol",
            },
            "temperature": {"kind": "number", "unit": "K", "description": "Target temperature"},
            "pressure": {
                "kind": "number",
                "unit": "GPa",
                "description": "NPT equilibration pressure",
            },
            "timestep": {"kind": "number", "unit": "ps", "description": "Integration timestep"},
            "production_steps": {
                "kind": "integer",
                "unit": "steps",
                "description": "Production length",
            },
            "dump_every": {
                "kind": "integer",
                "unit": "steps",
                "description": "Uniform trajectory stride",
            },
            "thermostat": {
                "kind": "string",
                "unit": None,
                "description": "Frozen global thermostat identity",
            },
        },
        parameter_values={
            "protocol": protocol,
            "temperature": parameters.temperature_K,
            "pressure": parameters.pressure_GPa,
            "timestep": parameters.timestep_ps,
            "production_steps": parameters.production_steps,
            "dump_every": parameters.dump_every,
            "thermostat": "global_nose_hoover",
        },
        adjustable_ranges={},
        stages=[
            {
                "stage_id": "npt_equilibration",
                "purpose": "Establish target density and cell",
                "ensemble": "NPT",
                "parameters": {},
                "expected_outputs": ["npt.final.restart", "cell-history.dat"],
            },
            {
                "stage_id": "fixed_cell_equilibration",
                "purpose": "Set the qualified mean cell and re-equilibrate",
                "ensemble": "NVT",
                "parameters": {},
                "expected_outputs": ["fixed-cell.restart"],
            },
            {
                "stage_id": "production",
                "purpose": "Sample fixed-cell self diffusion",
                "ensemble": "NVE" if parameters.protocol is DiffusionProtocol.STAGED_NVE else "NVT",
                "parameters": {},
                "expected_outputs": ["production.lammpstrj", "production-thermo.dat"],
            },
        ],
        expected_outputs=[
            {
                "path": "production.lammpstrj",
                "artifact_kind": "unwrapped_atomic_trajectory",
                "required": True,
                "unit": "angstrom",
            },
            {
                "path": "production-thermo.dat",
                "artifact_kind": "thermodynamic_timeseries",
                "required": True,
                "unit": None,
            },
        ],
        validation_rules=[
            {
                "rule_id": "fixed-cell",
                "severity": "error",
                "description": "Production cell remains fixed",
            },
            {
                "rule_id": "production-qualified",
                "severity": "error",
                "description": "Physical qualification passes before analysis",
            },
            {
                "rule_id": "msd-normal-diffusion",
                "severity": "warning",
                "description": "Unresolved diffusion has no reported zero coefficient",
            },
        ],
        analysis_contract={
            "method": "multi-time-origin Einstein MSD",
            "production_protocol": protocol,
            "cell": "fixed during production",
            "diffusion_dimensions": ["xyz", "x", "y", "z"],
            "unresolved_status": "DIFFUSION_NOT_RESOLVED",
        },
        recovery_rules=[
            {
                "failure_code": "DIFFUSION_NOT_RESOLVED",
                "action": "Retain diagnostics; request a separately approved new simulation if desired",  # noqa: E501
                "max_applications": 0,
            }
        ],
        stop_conditions=[
            "Missing or invalid production qualification",
            "Incomplete or nonuniform trajectory",
            "Changed model, recipe, or approved input hash",
        ],
    )


def build_diffusion_inputs(
    *,
    binding: DPModelBinding,
    state: SimulationStatePoint,
    parameters: DiffusionParameters,
    structure_path: str,
    replica_seed: int | None = None,
    cell_receipt: EquilibratedCellReceipt | None = None,
    fixed_cell_receipt: FixedCellEquilibrationReceipt | None = None,
    atom_style: Literal["atomic", "charge"] = "atomic",
) -> DiffusionInputBundle:
    """Prepare one replica stage; production requires a qualified fixed-cell restart."""
    if (
        parameters.pressure_GPa != state.pressure_GPa
        or parameters.temperature_K != state.temperature_K
    ):
        raise ValueError("diffusion parameters and model-bound state point differ")
    binding.validate_elements(state.elements)
    binding.validate_state(temperature_K=state.temperature_K, pressure_GPa=state.pressure_GPa)
    if not {"energy", "force"} <= set(binding.supported_computes):
        raise ValueError("diffusion requires model energy and force outputs")
    seed = parameters.replica_seeds[0] if replica_seed is None else replica_seed
    if seed not in parameters.replica_seeds:
        raise ValueError("replica seed is outside the frozen method card")
    if (
        not structure_path
        or structure_path.startswith(("/", "\\"))
        or ".." in structure_path.replace("\\", "/").split("/")
    ):
        raise ValueError("structure path must remain in the attempt directory")
    potential = render_common_lammps(binding=binding, state=state).potential_mod
    if cell_receipt is None:
        if fixed_cell_receipt is not None:
            raise ValueError("fixed-cell receipt requires its qualified NPT cell receipt")
        input_text = _npt_input(parameters, structure_path, seed, atom_style)
        task = DiffusionTaskInput(
            task_id=f"diffusion-npt-{seed}",
            stage="npt_equilibration",
            input_text=input_text,
            potential_mod=potential,
            expected_outputs=(
                "npt.final.restart",
                "npt.final.data",
                "cell-history.dat",
                "log.lammps",
            ),
            input_files=(structure_path,),
        )
        return DiffusionInputBundle(
            tasks=(task,),
            required_capabilities=(
                "lammps:fix/npt",
                "lammps:fix/nvt",
                "lammps:restart",
                "lammps:dump/custom-unwrapped",
            ),
            production_ready=False,
            cell_receipt_hash=None,
        )
    if not cell_receipt.qualified:
        raise ValueError("fixed-cell preparation requires a qualified NPT cell receipt")
    if cell_receipt.parent_task_id != f"diffusion-npt-{seed}":
        raise ValueError("cell receipt belongs to a different replica")
    if fixed_cell_receipt is None:
        input_text = _fixed_cell_equilibration_input(parameters, cell_receipt, atom_style)
        task = DiffusionTaskInput(
            task_id=f"diffusion-fixed-cell-{seed}",
            stage="fixed_cell_equilibration",
            input_text=input_text,
            potential_mod=potential,
            expected_outputs=("fixed-cell.restart", "fixed-cell-thermo.dat", "log.lammps"),
            depends_on=(cell_receipt.parent_task_id,),
            input_files=("npt.final.restart",),
        )
        return DiffusionInputBundle(
            tasks=(task,),
            required_capabilities=("lammps:change_box/remap", "lammps:fix/nvt", "lammps:restart"),
            production_ready=False,
            cell_receipt_hash=cell_receipt.source_hash,
        )
    if not fixed_cell_receipt.qualified:
        raise ValueError("production requires qualified fixed-cell equilibration")
    if fixed_cell_receipt.replica_seed != seed:
        raise ValueError("fixed-cell receipt belongs to a different replica")
    if fixed_cell_receipt.mean_cell != cell_receipt.mean_cell:
        raise ValueError("fixed-cell receipt changed the qualified mean cell")
    if fixed_cell_receipt.parent_task_id != f"diffusion-fixed-cell-{seed}":
        raise ValueError("fixed-cell receipt belongs to a different task")
    if (
        not fixed_cell_receipt.restart_path
        or fixed_cell_receipt.restart_path.startswith(("/", "\\"))
        or ".." in fixed_cell_receipt.restart_path.replace("\\", "/").split("/")
    ):
        raise ValueError("fixed-cell restart path must remain in the attempt directory")
    input_text = _production_input(parameters, fixed_cell_receipt.restart_path, atom_style)
    task = DiffusionTaskInput(
        task_id=f"diffusion-production-{seed}",
        stage="production",
        input_text=input_text,
        potential_mod=potential,
        expected_outputs=(
            "production.lammpstrj",
            "production-thermo.dat",
            "production.final.restart",
            "log.lammps",
        ),
        depends_on=(f"diffusion-fixed-cell-{seed}",),
        input_files=(fixed_cell_receipt.restart_path,),
    )
    return DiffusionInputBundle(
        tasks=(task,),
        required_capabilities=(
            "lammps:dump/custom-unwrapped",
            "lammps:fix/nve"
            if parameters.protocol is DiffusionProtocol.STAGED_NVE
            else "lammps:fix/nvt",
        ),
        production_ready=True,
        cell_receipt_hash=cell_receipt.source_hash,
    )


def _common_input(
    *, read_command: str, parameters: DiffusionParameters, atom_style: str
) -> list[str]:
    return [
        "units metal",
        "dimension 3",
        "boundary p p p",
        f"atom_style {atom_style}",
        read_command,
        "include potential.mod",
        f"timestep {parameters.timestep_ps:g}",
        f"thermo {parameters.thermo_every}",
        "thermo_style custom step temp press pe ke etotal vol lx ly lz xy xz yz",
        "thermo_modify flush yes",
    ]


def _npt_input(
    parameters: DiffusionParameters, structure_path: str, seed: int, atom_style: str
) -> str:
    pressure_bar = parameters.pressure_GPa * 10_000.0
    lines = _common_input(
        read_command=f"read_data {structure_path}", parameters=parameters, atom_style=atom_style
    )
    lines.extend(
        [
            "min_style cg",
            "minimize 0.0 1e-8 1000 10000",
            f"velocity all create {parameters.temperature_K * 0.25:g} {seed} mom yes rot yes dist gaussian",  # noqa: E501
            f"fix warmup all nvt temp {parameters.temperature_K * 0.25:g} {parameters.temperature_K:g} {parameters.tdamp_ps:g}",  # noqa: E501
            f"run {parameters.warmup_steps}",
            "unfix warmup",
            "variable box_lx equal lx",
            "variable box_ly equal ly",
            "variable box_lz equal lz",
            "variable box_xy equal xy",
            "variable box_xz equal xz",
            "variable box_yz equal yz",
            "variable box_xlo equal xlo",
            "variable box_ylo equal ylo",
            "variable box_zlo equal zlo",
            "variable cell_temp equal temp",
            "variable cell_press equal press",
            "variable cell_vol equal vol",
            f"fix cellhistory all ave/time 1 {parameters.thermo_every} {parameters.thermo_every} v_box_lx v_box_ly v_box_lz v_box_xy v_box_xz v_box_yz v_box_xlo v_box_ylo v_box_zlo v_cell_temp v_cell_press v_cell_vol file cell-history.dat",  # noqa: E501
            f"fix equil all npt temp {parameters.temperature_K:g} {parameters.temperature_K:g} {parameters.tdamp_ps:g} iso {pressure_bar:g} {pressure_bar:g} {parameters.pdamp_ps:g}",  # noqa: E501
            f"run {parameters.npt_equilibration_steps}",
            "unfix equil",
            "write_restart npt.final.restart",
            "write_data npt.final.data",
            "unfix cellhistory",
        ]
    )
    return "\n".join(lines)


def _fixed_cell_equilibration_input(
    parameters: DiffusionParameters, receipt: EquilibratedCellReceipt, atom_style: str
) -> str:
    cell = receipt.mean_cell
    lx, ly, lz = cell[0][0], cell[1][1], cell[2][2]
    xy, xz, yz = cell[1][0], cell[2][0], cell[2][1]
    xlo, ylo, zlo = receipt.lower_bounds_A
    lines = _common_input(
        read_command="read_restart npt.final.restart", parameters=parameters, atom_style=atom_style
    )
    lines.extend(
        [
            "change_box all triclinic",
            f"change_box all x final {xlo:g} {xlo + lx:g} y final {ylo:g} {ylo + ly:g} z final {zlo:g} {zlo + lz:g} xy final {xy:g} xz final {xz:g} yz final {yz:g} remap units box",  # noqa: E501
            "variable fixed_lx equal lx",
            "variable fixed_ly equal ly",
            "variable fixed_lz equal lz",
            "variable fixed_xy equal xy",
            "variable fixed_xz equal xz",
            "variable fixed_yz equal yz",
            "variable fixed_xlo equal xlo",
            "variable fixed_ylo equal ylo",
            "variable fixed_zlo equal zlo",
            "variable fixed_temp equal temp",
            "variable fixed_press equal press",
            "variable fixed_vol equal vol",
            f"fix cellhistory all ave/time 1 {parameters.thermo_every} {parameters.thermo_every} v_fixed_lx v_fixed_ly v_fixed_lz v_fixed_xy v_fixed_xz v_fixed_yz v_fixed_xlo v_fixed_ylo v_fixed_zlo v_fixed_temp v_fixed_press v_fixed_vol file fixed-cell-thermo.dat",  # noqa: E501
            f"fix equil all nvt temp {parameters.temperature_K:g} {parameters.temperature_K:g} {parameters.tdamp_ps:g}",  # noqa: E501
            f"run {parameters.nvt_equilibration_steps}",
            "unfix equil",
            "unfix cellhistory",
            "write_restart fixed-cell.restart",
            "write_data fixed-cell.data",
        ]
    )
    return "\n".join(lines)


def _production_input(parameters: DiffusionParameters, restart_path: str, atom_style: str) -> str:
    lines = _common_input(
        read_command=f"read_restart {restart_path}", parameters=parameters, atom_style=atom_style
    )
    if parameters.protocol is DiffusionProtocol.STAGED_NVE:
        lines.extend(
            [
                "fix equil all nve",
                f"run {parameters.nve_pre_equilibration_steps}",
                "unfix equil",
            ]
        )
    lines.extend(
        [
            "variable production_temp equal temp",
            "variable production_press equal press",
            "variable production_pe equal pe",
            "variable production_ke equal ke",
            "variable production_energy equal etotal",
            "variable production_vol equal vol",
            f"fix productionstats all ave/time 1 {parameters.thermo_every} {parameters.thermo_every} v_production_temp v_production_press v_production_pe v_production_ke v_production_energy v_production_vol file production-thermo.dat",  # noqa: E501
            f"dump trajectory all custom {parameters.dump_every} production.lammpstrj id type x y z xu yu zu ix iy iz",  # noqa: E501
            "dump_modify trajectory sort id",
            "fix production all nve"
            if parameters.protocol is DiffusionProtocol.STAGED_NVE
            else f"fix production all nvt temp {parameters.temperature_K:g} {parameters.temperature_K:g} {parameters.tdamp_ps:g}",  # noqa: E501
            f"run {parameters.production_steps}",
            "write_restart production.final.restart",
        ]
    )
    return "\n".join(lines)
