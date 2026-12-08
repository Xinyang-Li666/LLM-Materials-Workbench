"""Fixed-cell Green–Kubo contracts, reusing the existing MD stage controls."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from ..potentials.dp import DPModelBinding
from ..workflow.approval import content_hash
from .base import RecipeCard, ThermalConductivityRecipeCard, ViscosityRecipeCard
from .diffusion import DiffusionParameters, DiffusionProtocol

TransportProperty = Literal["thermal_conductivity", "shear_viscosity"]


class TransportParameters(DiffusionParameters):
    protocol: Literal[DiffusionProtocol.STAGED_NVE] = DiffusionProtocol.STAGED_NVE
    units: Literal["metal"] = "metal"
    properties: Annotated[tuple[TransportProperty, ...], Field(min_length=1)] = (
        "thermal_conductivity",
        "shear_viscosity",
    )
    replicas: Annotated[int, Field(strict=True, gt=0)] = 5
    replica_seeds: tuple[int, ...] = ()
    sample_every: Annotated[int, Field(strict=True, gt=0)]
    trajectory_every: Annotated[int, Field(strict=True, gt=0)]
    dump_every: int = 100
    thermo_every: int = 10

    @model_validator(mode="before")
    @classmethod
    def map_stage_controls(cls, data):
        if isinstance(data, dict):
            data = dict(data)
            count = data.get("replicas", 5)
            if "replica_seeds" not in data and type(count) is int and count > 0:
                data["replica_seeds"] = tuple(1729 + i * 104729 for i in range(count))
            data.setdefault("dump_every", data.get("trajectory_every", 100))
            data.setdefault("thermo_every", data.get("sample_every", 10))
            if "replica_seeds" in data and any(
                type(seed) is not int for seed in data["replica_seeds"]
            ):
                raise ValueError("seeds must be integers")
        return data

    @model_validator(mode="after")
    def validate_transport(self):
        if len(set(self.properties)) != len(self.properties):
            raise ValueError("transport properties must be unique")
        if len(self.replica_seeds) != self.replicas:
            raise ValueError("seed count must match replicas")
        if any(type(seed) is not int for seed in self.replica_seeds):
            raise ValueError("seeds must be integers")
        if self.nve_pre_equilibration_steps < 1:
            raise ValueError("NVE drift test is required")
        if self.thermo_every != self.sample_every or self.dump_every != self.trajectory_every:
            raise ValueError("transport and stage strides must agree")
        return self

    def md_parameters(self) -> DiffusionParameters:
        names = DiffusionParameters.model_fields
        return DiffusionParameters(**{name: getattr(self, name) for name in names})


def build_transport_recipe_cards(parameters: TransportParameters) -> tuple[RecipeCard, ...]:
    values = parameters.model_dump(mode="json")
    kinds = {
        "thermal_conductivity": (ThermalConductivityRecipeCard, ["xx", "yy", "zz"], "W/(m*K)"),
        "shear_viscosity": (ViscosityRecipeCard, ["xy", "xz", "yz"], "Pa*s"),
    }
    cards = []
    for kind in parameters.properties:
        card_type, components, unit = kinds[kind]
        cards.append(
            card_type.create(
                recipe_id=f"green-kubo-{kind}",
                recipe_version=1,
                property_kind=kind,
                applicability={
                    "material_systems": ["periodic bulk; phase applicability reviewed by user"],
                    "structure_types": ["orthogonal", "restricted triclinic"],
                    "temperature_range_K": dict(
                        minimum=parameters.temperature_K, maximum=parameters.temperature_K
                    ),
                    "pressure_range_GPa": dict(
                        minimum=parameters.pressure_GPa, maximum=parameters.pressure_GPa
                    ),
                    "required_model_properties": ["energy", "force", "virial"],
                },
                evidence_refs=[
                    "https://docs.lammps.org/Howto_kappa.html",
                    "https://docs.lammps.org/Howto_viscosity.html",
                ],
                parameter_schema={
                    "controls": dict(
                        kind="object", unit=None, description="Frozen joint production controls"
                    )
                },
                parameter_values={"controls": values},
                adjustable_ranges={},
                stages=[
                    dict(
                        stage_id=name,
                        purpose=name,
                        ensemble=ensemble,
                        parameters={},
                        expected_outputs=[output],
                    )
                    for name, ensemble, output in (
                        ("npt_equilibration", "NPT", "cell-history.dat"),
                        ("fixed_cell_equilibration", "NVT then short NVE", "fixed-cell.restart"),
                        ("production", "NVE", "transport.dat"),
                    )
                ],
                expected_outputs=[
                    dict(
                        path="transport.dat",
                        artifact_kind="uniform_timeseries",
                        required=True,
                        unit="metal",
                    )
                ],
                validation_rules=[
                    dict(
                        rule_id="production-qualification",
                        severity="error",
                        description="Bound stage evidence and physical diagnostics",
                    )
                ],
                analysis_contract=dict(
                    components=components,
                    mean="arithmetic",
                    output_unit=unit,
                    protocol="fixed_cell_nve",
                    input_units="metal",
                    current_definition="extensive",
                    phase_review="manual",
                ),
                recovery_rules=[],
                stop_conditions=["Invalid stage evidence or input identity"],
            )
        )
    return tuple(cards)


class TransportCapabilityReceipt(StrictContract):
    model_hash: Sha256Hex
    backend_hash: Sha256Hex
    lammps_version: NonEmptyStr
    deepmd_version: NonEmptyStr
    properties: Annotated[tuple[TransportProperty, ...], Field(min_length=1)]
    evidence_hash: Sha256Hex
    heat_current_applicable: bool = False
    reference_frame: NonEmptyStr
    heat_current_domain: Literal["solid_no_mass_diffusion", "single_component", "unsupported"]

    def check(self, binding, properties, backend_hash):
        if self.model_hash != binding.model_hash or self.backend_hash != backend_hash:
            raise ValueError("model/backend capability identity changed")
        if not set(properties) <= set(self.properties):
            raise ValueError("requested property is outside capability receipt")
        if "thermal_conductivity" in properties and (
            not self.heat_current_applicable or self.heat_current_domain == "unsupported"
        ):
            raise ValueError("heat current has not passed the small regression/definition check")


class TransportStageReceipt(StrictContract):
    parent_task_id: NonEmptyStr
    replica_id: NonEmptyStr | None = None
    segment_id: NonEmptyStr | None = None
    source_attempt_id: NonEmptyStr | None = None
    source_scheduler_job_id: NonEmptyStr | None = None
    start_step: Annotated[int, Field(ge=0)] | None = None
    end_step: Annotated[int, Field(ge=0)] | None = None
    start_time_ps: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    end_time_ps: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    model_hash: Sha256Hex
    parameters_hash: Sha256Hex
    source_hash: Sha256Hex
    restart_hash: Sha256Hex
    restart_path: NonEmptyStr
    mean_temperature_K: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    cell_relative_deviation: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    energy_drift_eV_per_atom_ps: Annotated[float, Field(allow_inf_nan=False)]

    @model_validator(mode="after")
    def validate_segment_range(self):
        if (
            self.start_step is not None
            and self.end_step is not None
            and self.end_step < self.start_step
        ):
            raise ValueError("segment end_step cannot precede start_step")
        if (
            self.start_time_ps is not None
            and self.end_time_ps is not None
            and self.end_time_ps < self.start_time_ps
        ):
            raise ValueError("segment end_time_ps cannot precede start_time_ps")
        return self


class TransportTaskInput(StrictContract):
    task_id: NonEmptyStr
    stage: NonEmptyStr
    input_text: NonEmptyStr
    potential_mod: NonEmptyStr
    expected_outputs: tuple[NonEmptyStr, ...]
    input_files: tuple[NonEmptyStr, ...]
    depends_on: tuple[NonEmptyStr, ...] = ()
    source_hashes: dict[NonEmptyStr, Sha256Hex] = {}


class TransportInputBundle(StrictContract):
    tasks: tuple[TransportTaskInput, ...]
    recipe_hashes: tuple[Sha256Hex, ...]
    parameters_hash: Sha256Hex
    model_hash: Sha256Hex
    production_ready: bool


def build_transport_inputs(
    *,
    binding: DPModelBinding,
    parameters: TransportParameters,
    run_id: str,
    stage: str,
    structure_path: str,
    cell_receipt=None,
    fixed_cell_receipts=(),
    drift_receipts=(),
    capability: TransportCapabilityReceipt | None = None,
    backend_hash: str | None = None,
) -> TransportInputBundle:
    """Prepare one bounded stage; predecessor receipts prevent speculative production."""
    from .diffusion import FixedCellEquilibrationReceipt, build_diffusion_inputs
    from .render import SimulationStatePoint
    from .transport_render import potential_input, render_transport_production, safe_input_path

    safe_input_path(run_id)
    safe_input_path(structure_path)
    if stage not in {
        "probe",
        "npt_equilibration",
        "fixed_cell_equilibration",
        "drift",
        "production",
    }:
        raise ValueError("unknown transport stage")
    p = parameters
    state = SimulationStatePoint(
        elements=tuple(binding.type_map), temperature_K=p.temperature_K, pressure_GPa=p.pressure_GPa
    )
    md = p.md_parameters()
    params_hash = content_hash(p)
    potential = potential_input(binding, p.temperature_K, p.pressure_GPa)
    tasks = []
    if stage in {"fixed_cell_equilibration", "drift", "production"}:
        if cell_receipt is None or not cell_receipt.qualified:
            raise ValueError("qualified shared cell receipt required")
        if cell_receipt.parent_task_id != f"{run_id}-npt":
            raise ValueError("shared cell belongs to another run")
    if stage == "production":
        if capability is None or backend_hash is None:
            raise ValueError("production requires model/backend capability receipt")
        capability.check(binding, p.properties, backend_hash)
    seeds = p.replica_seeds if stage not in {"probe", "npt_equilibration"} else p.replica_seeds[:1]
    for seed in seeds:
        parents, inputs, hashes = (), (structure_path,), {}
        if stage == "npt_equilibration":
            base = build_diffusion_inputs(
                binding=binding, state=state, parameters=md, structure_path=structure_path
            ).tasks[0]
            task_id, text, outputs = f"{run_id}-npt", base.input_text, base.expected_outputs
        elif stage == "probe":
            text = render_transport_production(
                binding=binding,
                restart_path="probe.restart",
                timestep_ps=p.timestep_ps,
                steps=p.sample_every,
                sample_every=p.sample_every,
                trajectory_every=p.sample_every,
                properties=p.properties,
            )
            text = text.replace("read_restart probe.restart", f"read_data {structure_path}")
            text = text.replace(f"run {p.sample_every}", "run 0")
            task_id, outputs = f"{run_id}-probe", ("log.lammps",)
        elif stage == "fixed_cell_equilibration":
            # Adapt only the parent-ID convention, keeping the measured cell/source immutable.
            adjusted = type(cell_receipt).model_validate(
                {**cell_receipt.model_dump(), "parent_task_id": f"diffusion-npt-{seed}"}
            )
            base = build_diffusion_inputs(
                binding=binding,
                state=state,
                parameters=md,
                structure_path=structure_path,
                replica_seed=seed,
                cell_receipt=adjusted,
            ).tasks[0]
            text = base.input_text
            actual_seed = seed % 2147483646 + 1
            text = text.replace(f" {actual_seed} mom yes", f" {seed} mom yes")
            task_id = f"{run_id}-fixed-{seed}"
            parents, inputs = (cell_receipt.parent_task_id,), ("npt.final.restart",)
            hashes = {"cell_receipt": content_hash(cell_receipt)}
            outputs = (
                "fixed-cell.restart",
                "fixed-cell.data",
                "fixed-cell-thermo.dat",
                "log.lammps",
            )
        else:
            if stage == "drift":
                matches = [r for r in fixed_cell_receipts if r.replica_seed == seed]
                if len(matches) != 1:
                    raise ValueError("one qualified fixed-cell receipt per seed is required")
                receipt: FixedCellEquilibrationReceipt = matches[0]
                if not receipt.qualified or receipt.mean_cell != cell_receipt.mean_cell:
                    raise ValueError("fixed-cell qualification failed or changed cell")
                if receipt.parent_task_id != f"{run_id}-fixed-{seed}":
                    raise ValueError("fixed-cell receipt belongs to another run/seed")
                length, restart = p.nve_pre_equilibration_steps, receipt.restart_path
                if length % p.sample_every or length % p.trajectory_every:
                    raise ValueError("drift stage length must align with sampling strides")
                hashes = {"fixed_cell_receipt": content_hash(receipt)}
            else:
                matches = [
                    r for r in drift_receipts if r.parent_task_id == f"{run_id}-drift-{seed}"
                ]
                if len(matches) != 1:
                    raise ValueError("one qualified drift receipt per replica is required")
                receipt = matches[0]
                if (
                    receipt.model_hash != binding.model_hash
                    or receipt.parameters_hash != params_hash
                    or abs(receipt.mean_temperature_K - p.temperature_K)
                    > p.max_temperature_deviation_K
                    or receipt.cell_relative_deviation > p.max_cell_relative_deviation
                    or abs(receipt.energy_drift_eV_per_atom_ps)
                    > p.max_nve_energy_drift_eV_per_atom_ps
                ):
                    raise ValueError("drift qualification failed or identity changed")
                length, restart = p.production_steps, receipt.restart_path
                hashes = {
                    restart: receipt.restart_hash,
                    "drift_receipt": content_hash(receipt),
                    "capability_receipt": content_hash(capability),
                }
            text = render_transport_production(
                binding=binding,
                restart_path=restart,
                timestep_ps=p.timestep_ps,
                steps=length,
                sample_every=p.sample_every,
                trajectory_every=p.trajectory_every,
                properties=p.properties,
            )
            if stage == "drift":
                text = text.replace("production.final.restart", "drift.restart")
            task_id = f"{run_id}-{stage}-{seed}"
            parents, inputs = (receipt.parent_task_id,), (restart,)
            outputs = (
                "transport.dat",
                "production.lammpstrj",
                "log.lammps",
                "drift.restart" if stage == "drift" else "production.final.restart",
            )
        tasks.append(
            TransportTaskInput(
                task_id=task_id,
                stage=stage,
                input_text=text,
                potential_mod=potential,
                expected_outputs=outputs,
                input_files=inputs,
                depends_on=parents,
                source_hashes=hashes,
            )
        )
    return TransportInputBundle(
        tasks=tuple(tasks),
        recipe_hashes=tuple(c.content_hash for c in build_transport_recipe_cards(p)),
        parameters_hash=params_hash,
        model_hash=binding.model_hash,
        production_ready=stage == "production",
    )
