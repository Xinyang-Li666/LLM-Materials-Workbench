"""Thin, explicit-type-map binding to pymatgen's standard LAMMPS reader."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from pymatgen.core.periodic_table import Element
from pymatgen.core.structure import Structure
from pymatgen.io.lammps.data import LammpsData


def _read_data(path: Path, atom_style: str | None) -> LammpsData:
    header_style = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            match = re.match(r"^\s*Atoms\s*(?:#\s*(\w+))?\s*$", line)
            if match:
                header_style = match.group(1)
                break
    if header_style and atom_style and header_style != atom_style:
        raise ValueError("LAMMPS atom style differs from artifact metadata")
    selected = atom_style or header_style
    if selected not in {"atomic", "charge"}:
        raise ValueError("LAMMPS data requires an explicit atomic or charge atom style")
    return LammpsData.from_file(str(path), atom_style=selected, sort_id=True)


def _structure(data: LammpsData, type_map: Mapping[int, str]) -> Structure:
    if not type_map or any(type(key) is not int or key < 1 for key in type_map):
        raise ValueError("LAMMPS data requires an explicit positive integer element map")
    atoms = data.atoms.sort_index()
    if not atoms.index.is_unique:
        raise ValueError("LAMMPS atom IDs must be unique")
    raw_types = atoms["type"].to_numpy(dtype=float)
    if not np.all(np.isfinite(raw_types)) or not np.all(raw_types == np.floor(raw_types)):
        raise ValueError("LAMMPS atom types must be finite integers")
    types = raw_types.astype(int)
    if not set(types) <= set(type_map):
        raise ValueError("LAMMPS element map is missing occupied atom types")
    coords = atoms[["x", "y", "z"]].to_numpy(dtype=float)
    lattice = data.box.to_lattice()
    if not np.all(np.isfinite(coords)) or not np.all(np.isfinite(lattice.matrix)):
        raise ValueError("LAMMPS geometry must be finite")
    coords -= np.asarray(data.box.bounds)[:, 0]
    return Structure(
        lattice,
        [Element(type_map[int(index)]) for index in types],
        coords,
        coords_are_cartesian=True,
        to_unit_cell=True,
    )


def read_lammps_structure(
    path: Path, *, type_map: Mapping[int, str], atom_style: str | None = None
) -> Structure:
    """Read full restricted-triclinic geometry without guessing type IDs as atomic numbers."""
    return _structure(_read_data(path, atom_style), type_map)


def validate_lammps_export(
    path: Path,
    source: Structure,
    *,
    type_map: Mapping[int, str],
    atom_style: str | None = None,
) -> bool:
    """Verify the standard reader's geometry, atom identities and entire mass table.

    Export may rotate Cartesian axes or wrap coordinates, but must retain the
    lattice metric and site identities. Return whether the actual box is tilted.
    """
    data = _read_data(path, atom_style)
    restored = _structure(data, type_map)
    if sorted(type_map) != list(range(1, len(type_map) + 1)):
        raise ValueError("full LAMMPS type map must be contiguous from 1")
    if len(set(type_map.values())) != len(type_map):
        raise ValueError("full LAMMPS type map elements must be unique")
    if set(data.masses.index) != set(type_map):
        raise ValueError("LAMMPS mass table did not retain the full model type map")
    for index, symbol in type_map.items():
        actual = float(data.masses.loc[index, "mass"])
        if not np.isclose(actual, float(Element(symbol).atomic_mass), rtol=1e-6, atol=5e-4):
            raise ValueError(f"LAMMPS mass does not match model type {index}")
    if len(restored) != len(source) or restored.species != source.species:
        raise ValueError("LAMMPS round-trip changed atom identities or order")
    if not np.allclose(
        restored.lattice.metric_tensor, source.lattice.metric_tensor, rtol=1e-8, atol=1e-8
    ):
        raise ValueError("LAMMPS round-trip changed the lattice metric")
    delta = restored.frac_coords - source.frac_coords
    delta -= np.rint(delta)
    if np.any(np.linalg.norm(delta @ restored.lattice.matrix, axis=1) > 1e-7):
        raise ValueError("LAMMPS round-trip changed periodic atom coordinates")
    return data.box.tilt is not None
