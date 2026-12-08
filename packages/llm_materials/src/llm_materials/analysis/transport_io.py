"""Read instantaneous LAMMPS ave/time transport output without repairing gaps."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .transport_models import TransportSeries, TransportSeriesContract, transport_sampling_axis


def load_transport_series(
    path: Path, contract: TransportSeriesContract, *, memory_budget_bytes: int = 1_000_000_000
) -> TransportSeries:
    has_heat = "thermal_conductivity" in contract.properties
    has_pressure = "shear_viscosity" in contract.properties
    columns = 1 + 3 * has_heat + 6 * has_pressure + 4
    # Include parsing, immutable Python scalars/tuples and zero-padded FFT temporaries.
    estimate = contract.expected_samples * (columns * 64 + 6 * 128)
    if estimate > memory_budget_bytes or path.stat().st_size * 4 > memory_budget_bytes:
        raise ValueError("transport memory budget exceeded")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != contract.source_hash:
        raise ValueError("transport source hash mismatch")
    data = np.loadtxt(path, comments="#", ndmin=2)
    if data.shape != (contract.expected_samples, columns) or not np.isfinite(data).all():
        raise ValueError("invalid transport shape or non-finite samples")
    if contract.last_step is None:
        axis = tuple(
            contract.first_step + index * contract.sample_every
            for index in range(contract.expected_samples)
        )
    else:
        axis = transport_sampling_axis(
            contract.first_step, contract.last_step, contract.sample_every
        )
    expected = np.asarray(axis, dtype=np.int64)
    if not np.array_equal(data[:, 0], expected):
        raise ValueError("transport time axis contains gaps, overlap or unexpected steps")
    offset = 1
    heat = data[:, offset : offset + 3] if has_heat else None
    offset += 3 * has_heat
    pressure = data[:, offset + 3 : offset + 6] if has_pressure else None
    offset += 6 * has_pressure
    temperature, energy, volume, global_pressure = data[:, offset:].T
    if np.any(temperature <= 0) or np.any(volume <= 0):
        raise ValueError("temperature and volume must be positive")
    return TransportSeries(
        contract=contract,
        times_ps=tuple(data[:, 0] * contract.timestep_ps),
        heat_current=None if heat is None else tuple(map(tuple, heat)),
        shear_pressure=None if pressure is None else tuple(map(tuple, pressure)),
        temperature_K=tuple(temperature),
        energy_eV=tuple(energy),
        volume_A3=tuple(volume),
        pressure_bar=tuple(global_pressure),
    )
