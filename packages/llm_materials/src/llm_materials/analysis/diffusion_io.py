"""MDAnalysis-backed loading and integrity checks for LAMMPS diffusion trajectories."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..recipes.diffusion import (
    CellHistorySample,
    DiffusionParameters,
    DiffusionProtocol,
    ProductionQualification,
    qualify_diffusion_production,
)
from .diffusion_models import TrajectoryContract
from .io import sha256_file


class DiffusionCapabilityUnavailable(RuntimeError):
    """Raised when optional diffusion analysis dependencies are unavailable."""


@dataclass(frozen=True)
class DiffusionTrajectory:
    universe: object
    times_ps: np.ndarray
    positions_A: np.ndarray
    atom_ids: np.ndarray
    lammps_types: np.ndarray
    cells_A: np.ndarray
    element_by_type: dict[int, str]
    masses_amu: dict[str, float]
    source_hashes: dict[str, str]
    source_refs: tuple[str, ...]
    memory_estimate_bytes: int


@dataclass(frozen=True)
class DiffusionThermoSample:
    step: int
    temperature_K: float
    pressure_GPa: float
    potential_energy_eV: float
    kinetic_energy_eV: float
    total_energy_eV: float
    volume_A3: float


def estimate_diffusion_memory_bytes(n_frames: int, n_atoms: int) -> int:
    """Conservative bound for coordinates, transformed arrays, MSD and FFT workspaces."""
    return n_frames * n_atoms * 128 + n_frames * (9 * 8 + 4 * 8)


def read_lammps_cell_history(
    path: Path, *, cell_prefix: str = "box", thermo_prefix: str = "cell"
) -> tuple[CellHistorySample, ...]:
    """Read the scalar-mode `fix ave/time` output emitted by the diffusion recipes."""
    names = (
        f"v_{cell_prefix}_lx",
        f"v_{cell_prefix}_ly",
        f"v_{cell_prefix}_lz",
        f"v_{cell_prefix}_xy",
        f"v_{cell_prefix}_xz",
        f"v_{cell_prefix}_yz",
        f"v_{cell_prefix}_xlo",
        f"v_{cell_prefix}_ylo",
        f"v_{cell_prefix}_zlo",
        f"v_{thermo_prefix}_temp",
        f"v_{thermo_prefix}_press",
        f"v_{thermo_prefix}_vol",
    )
    rows = _read_fix_ave_time(path, names)
    samples = []
    for values in rows:
        step = _integer_step(values[0])
        lx, ly, lz, xy, xz, yz = values[1:7]
        xlo, ylo, zlo = values[7:10]
        temperature, pressure_bar, volume = values[10:13]
        samples.append(
            CellHistorySample(
                step=step,
                cell=((lx, 0.0, 0.0), (xy, ly, 0.0), (xz, yz, lz)),
                lower_bounds_A=(xlo, ylo, zlo),
                temperature_K=temperature,
                pressure_GPa=pressure_bar / 10_000.0,
                volume_A3=volume,
            )
        )
    if len(samples) < 2:
        raise ValueError("cell history requires at least two samples")
    if any(right.step <= left.step for left, right in zip(samples, samples[1:], strict=False)):
        raise ValueError("cell history steps must be strictly increasing")
    return tuple(samples)


def read_lammps_production_thermo(path: Path) -> tuple[DiffusionThermoSample, ...]:
    """Read production statistics with strict column identity and timestep checks."""
    rows = _read_fix_ave_time(
        path,
        (
            "v_production_temp",
            "v_production_press",
            "v_production_pe",
            "v_production_ke",
            "v_production_energy",
            "v_production_vol",
        ),
    )
    result = tuple(
        DiffusionThermoSample(
            step=_integer_step(values[0]),
            temperature_K=values[1],
            pressure_GPa=values[2] / 10_000.0,
            potential_energy_eV=values[3],
            kinetic_energy_eV=values[4],
            total_energy_eV=values[5],
            volume_A3=values[6],
        )
        for values in rows
    )
    if len(result) < 2:
        raise ValueError("production thermo output requires at least two samples")
    if any(right.step <= left.step for left, right in zip(result, result[1:], strict=False)):
        raise ValueError("production thermo steps must be strictly increasing")
    return result


def qualify_production_outputs(
    thermo: tuple[DiffusionThermoSample, ...],
    cells_A: np.ndarray,
    *,
    atom_count: int,
    protocol: DiffusionProtocol,
    source_hash: str,
    parameters: DiffusionParameters,
    nvt_damping_time_ps: float | None = None,
    phase_evidence_ref: str | None = None,
) -> ProductionQualification:
    """Derive thermodynamic eligibility from validated production outputs."""
    if len(thermo) < 2 or atom_count <= 0:
        raise ValueError("production qualification requires samples and a positive atom count")
    cells = np.asarray(cells_A, dtype=float)
    if cells.ndim != 3 or cells.shape[1:] != (3, 3) or len(cells) < 2:
        raise ValueError("production cells must have shape (frames, 3, 3)")
    if not np.isfinite(cells).all() or np.any(np.linalg.det(cells) <= 0):
        raise ValueError("production trajectory contains invalid cells")
    steps = np.asarray([sample.step for sample in thermo], dtype=float)
    if np.any(np.diff(steps) <= 0):
        raise ValueError("production thermo steps must be strictly increasing")
    times_ns = steps * parameters.timestep_ps / 1000.0
    temperatures = np.asarray([sample.temperature_K for sample in thermo])
    mean_cell = np.mean(cells, axis=0)
    denominator = float(np.linalg.norm(mean_cell))
    cell_deviation = float(np.max(np.linalg.norm(cells - mean_cell, axis=(1, 2)) / denominator))
    temperature_trend = float(np.polyfit(times_ns, temperatures, 1)[0])
    energy_drift = None
    if protocol is DiffusionProtocol.STAGED_NVE:
        total_energy = np.asarray([sample.total_energy_eV for sample in thermo]) / atom_count
        time_ps = steps * parameters.timestep_ps
        energy_drift = float(np.polyfit(time_ps, total_energy, 1)[0])
    return qualify_diffusion_production(
        protocol=protocol,
        source_hash=source_hash,
        cell_max_relative_deviation=cell_deviation,
        temperature_mean_K=float(np.mean(temperatures)),
        pressure_mean_GPa=float(np.mean([sample.pressure_GPa for sample in thermo])),
        temperature_trend_K_per_ns=temperature_trend,
        parameters=parameters,
        nve_energy_drift_eV_per_atom_ps=energy_drift,
        nvt_damping_time_ps=nvt_damping_time_ps,
        phase_evidence_ref=phase_evidence_ref,
    )


def _read_fix_ave_time(path: Path, expected_names: tuple[str, ...]) -> list[list[float]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ValueError(f"LAMMPS averaged output is unavailable: {path.name}") from error
    expected_header = ("TimeStep", *expected_names)
    header: tuple[str, ...] | None = None
    rows = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            candidate = tuple(stripped[1:].strip().split())
            if candidate and candidate[0] == "TimeStep":
                if header is not None:
                    raise ValueError("LAMMPS averaged output contains duplicate headers")
                header = candidate
            continue
        if header is None:
            raise ValueError("LAMMPS averaged output is missing its column header")
        try:
            values = [float(value) for value in stripped.split()]
        except ValueError as error:
            raise ValueError("LAMMPS averaged output contains a nonnumeric row") from error
        if len(values) != len(expected_header):
            raise ValueError("LAMMPS averaged output contains a truncated or extra-column row")
        if any(not math.isfinite(value) for value in values):
            raise ValueError("LAMMPS averaged output contains a nonfinite value")
        rows.append(values)
    if header != expected_header:
        raise ValueError(f"LAMMPS averaged output columns differ: expected {expected_header}")
    if not rows:
        raise ValueError("LAMMPS averaged output contains no data rows")
    return rows


def _integer_step(value: float) -> int:
    step = round(value)
    if step < 0 or not math.isclose(value, step, abs_tol=1e-8):
        raise ValueError("LAMMPS averaged output timestep is not a non-negative integer")
    return step


def load_diffusion_trajectory(
    paths: tuple[Path, ...], contract: TrajectoryContract, *, memory_limit_bytes: int
) -> DiffusionTrajectory:
    """Load a fixed-cell LAMMPS dump using MDAnalysis and verify provenance/time/IDs."""
    try:
        import MDAnalysis as mda
        from MDAnalysis.lib.mdamath import triclinic_vectors
    except ImportError as error:
        raise DiffusionCapabilityUnavailable(
            "CAPABILITY_UNAVAILABLE: install llm-materials[diffusion]"
        ) from error
    if len(paths) != len(contract.segment_refs):
        raise ValueError("trajectory paths must exactly match the source segment contract")
    hashes: dict[str, str] = {}
    for reference, path in zip(contract.segment_refs, paths, strict=True):
        if not path.is_file():
            raise ValueError(f"trajectory segment is missing: {reference}")
        digest = sha256_file(path)
        if digest != contract.segment_hashes[reference]:
            raise ValueError(f"trajectory segment hash mismatch: {reference}")
        hashes[reference] = digest

    universe = mda.Universe(
        *(str(path) for path in paths),
        format="LAMMPSDUMP",
        dt=contract.timestep_ps,
        timeunit="ps",
        lammps_coordinate_convention="unwrapped",
        additional_columns=["id", "type"],
    )
    n_frames = len(universe.trajectory)
    n_atoms = universe.atoms.n_atoms
    estimated_bytes = estimate_diffusion_memory_bytes(n_frames, n_atoms)
    if estimated_bytes > memory_limit_bytes:
        universe.trajectory.close()
        raise MemoryError(
            f"diffusion trajectory needs about {estimated_bytes} bytes, "
            f"above the {memory_limit_bytes}-byte limit"
        )

    atom_ids = np.asarray(universe.atoms.ids, dtype=np.int64)
    types = np.asarray(universe.atoms.types, dtype=str)
    try:
        lammps_types = types.astype(np.int64)
    except ValueError as error:
        universe.trajectory.close()
        raise ValueError("LAMMPS atom types must be integer IDs") from error
    if len(set(atom_ids.tolist())) != n_atoms:
        universe.trajectory.close()
        raise ValueError("atom IDs must be unique")
    if set(lammps_types.tolist()) - set(contract.lammps_type_map):
        universe.trajectory.close()
        raise ValueError("trajectory contains a type absent from the approved sparse map")
    masses = np.asarray(
        [contract.masses_amu[contract.lammps_type_map[int(type_id)]] for type_id in lammps_types],
        dtype=float,
    )
    universe.atoms.masses = masses

    frame_steps: list[int] = []
    position_frames: list[np.ndarray] = []
    cell_frames: list[np.ndarray] = []
    reference_cell: np.ndarray | None = None
    for ts in universe.trajectory:
        step = int(ts.data.get("step", -1))
        frame_steps.append(step)
        current_ids = np.asarray(ts.data.get("id", atom_ids), dtype=np.int64)
        if len(current_ids) != n_atoms or set(current_ids.tolist()) != set(atom_ids.tolist()):
            universe.trajectory.close()
            raise ValueError("atom IDs changed between trajectory frames")
        frame_types = np.asarray(ts.data.get("type", lammps_types), dtype=np.int64)
        if frame_types.shape != lammps_types.shape or not np.array_equal(frame_types, lammps_types):
            universe.trajectory.close()
            raise ValueError("atom types or their order changed between trajectory frames")
        matrix = np.asarray(triclinic_vectors(ts.dimensions), dtype=float)
        if not np.isfinite(matrix).all() or np.linalg.det(matrix) <= 0:
            universe.trajectory.close()
            raise ValueError("trajectory contains an invalid or flipped cell")
        if reference_cell is None:
            reference_cell = matrix.copy()
        deviation = float(np.linalg.norm(matrix - reference_cell) / np.linalg.norm(reference_cell))
        if deviation > contract.cell_relative_tolerance:
            universe.trajectory.close()
            raise ValueError("UNSUPPORTED_VARIABLE_CELL: production cell exceeds tolerance")
        position_frames.append(np.asarray(ts.positions, dtype=float).copy())
        cell_frames.append(matrix)
    if len(frame_steps) < 2:
        universe.trajectory.close()
        raise ValueError("trajectory requires at least two frames")
    step_deltas = np.diff(frame_steps)
    if np.any(step_deltas != contract.expected_stride_steps):
        universe.trajectory.close()
        raise ValueError("trajectory has missing, duplicate, or irregularly spaced frames")
    times = np.asarray(frame_steps, dtype=float) * contract.timestep_ps
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        universe.trajectory.close()
        raise ValueError("trajectory time axis is invalid")
    return DiffusionTrajectory(
        universe=universe,
        times_ps=times,
        positions_A=np.asarray(position_frames),
        atom_ids=atom_ids,
        lammps_types=lammps_types,
        cells_A=np.asarray(cell_frames),
        element_by_type=dict(contract.lammps_type_map),
        masses_amu=dict(contract.masses_amu),
        source_hashes=hashes,
        source_refs=contract.segment_refs,
        memory_estimate_bytes=estimated_bytes,
    )
