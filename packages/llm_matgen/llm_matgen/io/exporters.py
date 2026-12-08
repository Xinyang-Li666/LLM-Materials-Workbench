"""Safe exporters with parser round-trip verification."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field
from pymatgen.core import Structure
from pymatgen.core.periodic_table import Element
from pymatgen.io.cif import CifWriter
from pymatgen.io.lammps.data import LammpsData
from pymatgen.io.vasp import Poscar
from pymatgen.analysis.structure_matcher import StructureMatcher
from uuid import uuid4

from llm_matgen.generators.models import OutputFormat
from llm_matgen.io.readers import read_structure


class ExportOptions(BaseModel):
    formats: list[OutputFormat] = Field(default_factory=lambda: [OutputFormat.POSCAR])
    output_dir: Path = Path("./output")
    poscar_direct: bool = True
    lammps_atom_style: str = "charge"
    lammps_type_map: dict[int, str] | None = None


@dataclass
class ExportArtifact:
    structure_id: str
    format: OutputFormat
    path: Path
    sha256: str
    n_atoms: int
    formula: str
    metadata: dict[str, object]


@dataclass
class ExportResult:
    artifacts: list[ExportArtifact]


class StructureExporter:
    @staticmethod
    def _normalized_mson(structure: Structure) -> dict[str, object]:
        return json.loads(
            json.dumps(
                structure.as_dict(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        )

    @staticmethod
    def _geometry_equivalent(left: Structure, right: Structure) -> bool:
        matcher = StructureMatcher(
            primitive_cell=False,
            scale=False,
            attempt_supercell=False,
            ltol=1e-5,
            stol=1e-5,
            angle_tol=1e-3,
        )
        return bool(matcher.fit(left, right))

    def export_structure(
        self,
        structure: Structure,
        structure_id: str,
        options: ExportOptions,
    ) -> ExportResult:
        self._validate_structure_id(structure_id)
        output_dir = options.output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        artifacts: list[ExportArtifact] = []
        for fmt in dict.fromkeys(options.formats):
            path = self._next_path(output_dir, structure_id, fmt)
            metadata = self._write(structure, path, fmt, options)
            read_kwargs = {}
            if fmt is OutputFormat.LAMMPS_DATA:
                read_kwargs["lammps_element_map"] = {
                    int(key): value for key, value in metadata["type_map"].items()
                }
            restored = read_structure(path, fmt=fmt.value, **read_kwargs)
            if (
                restored.num_sites != structure.num_sites
                or restored.composition != structure.composition
            ):
                path.unlink(missing_ok=True)
                raise ValueError(f"{fmt.value} round-trip changed structure composition")
            if fmt in {OutputFormat.POSCAR, OutputFormat.CIF} and not self._geometry_equivalent(
                restored, structure
            ):
                path.unlink(missing_ok=True)
                raise ValueError(f"{fmt.value} round-trip changed structure geometry")
            if fmt is OutputFormat.MSON and self._normalized_mson(
                restored
            ) != self._normalized_mson(structure):
                path.unlink(missing_ok=True)
                raise ValueError("mson round-trip changed structure semantics")
            data = path.read_bytes()
            artifacts.append(
                ExportArtifact(
                    structure_id=structure_id,
                    format=fmt,
                    path=path,
                    sha256=hashlib.sha256(data).hexdigest(),
                    n_atoms=restored.num_sites,
                    formula=restored.composition.reduced_formula,
                    metadata=metadata,
                )
            )
        return ExportResult(artifacts=artifacts)

    @staticmethod
    def _validate_structure_id(structure_id: str) -> None:
        if (
            not structure_id
            or ".." in structure_id
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", structure_id) is None
        ):
            raise ValueError("structure_id must be a safe relative filename")

    @staticmethod
    def _next_path(output_dir: Path, structure_id: str, fmt: OutputFormat) -> Path:
        extension = {
            OutputFormat.POSCAR: ".vasp",
            OutputFormat.MSON: ".mson.json",
            OutputFormat.CIF: ".cif",
            OutputFormat.LAMMPS_DATA: ".data",
        }[fmt]
        candidate = output_dir / f"{structure_id}{extension}"
        index = 1
        while candidate.exists():
            candidate = output_dir / f"{structure_id}-{index}{extension}"
            index += 1
        return candidate

    @staticmethod
    def _write(
        structure: Structure,
        path: Path,
        fmt: OutputFormat,
        options: ExportOptions,
    ) -> dict[str, object]:
        if fmt is OutputFormat.POSCAR:
            Poscar(structure, sort_structure=True).write_file(
                path,
                direct=options.poscar_direct,
            )
            return {}
        elif fmt is OutputFormat.MSON:
            temporary = path.with_name(f".mson-{uuid4().hex[:12]}.tmp")
            try:
                with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                    json.dump(
                        structure.as_dict(),
                        handle,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    handle.write("\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                restored = read_structure(temporary, fmt="mson")
                if StructureExporter._normalized_mson(
                    restored
                ) != StructureExporter._normalized_mson(structure):
                    raise ValueError("mson temporary round-trip changed structure semantics")
                os.replace(temporary, path)
            except Exception:
                temporary.unlink(missing_ok=True)
                raise
            return {"identity_version": "v2", "preserves_site_properties": True}
        elif fmt is OutputFormat.CIF:
            CifWriter(structure).write_file(path)
            return {}
        if fmt is OutputFormat.LAMMPS_DATA:
            return StructureExporter._write_lammps_data(
                structure,
                path,
                options.lammps_atom_style,
                options.lammps_type_map,
            )
        raise ValueError(f"format is not implemented by this exporter: {fmt.value}")

    @staticmethod
    def _write_lammps_data(
        structure: Structure,
        path: Path,
        atom_style: str,
        requested_type_map: dict[int, str] | None = None,
    ) -> dict[str, object]:
        if "selective_dynamics" in structure.site_properties:
            raise ValueError(
                "LAMMPS data export would lose selective dynamics/fixed-layer information"
            )
        if atom_style not in {"charge", "atomic"}:
            raise ValueError(f"unsupported LAMMPS atom style: {atom_style}")
        structure_symbols: list[str] = []
        for site in structure:
            if not site.is_ordered:
                raise ValueError("LAMMPS data export requires ordered site occupancies")
            symbol = site.specie.symbol
            if symbol not in structure_symbols:
                structure_symbols.append(symbol)

        if requested_type_map is None:
            symbols = sorted(structure_symbols)
            normalized_type_map = {
                index: symbol for index, symbol in enumerate(symbols, start=1)
            }
        else:
            normalized_type_map = dict(sorted(requested_type_map.items()))
            expected_ids = list(range(1, len(normalized_type_map) + 1))
            if list(normalized_type_map) != expected_ids:
                raise ValueError("LAMMPS type map ids must be contiguous and start at 1")
            if len(set(normalized_type_map.values())) != len(normalized_type_map):
                raise ValueError("LAMMPS type map elements must be unique")
            missing = sorted(set(structure_symbols) - set(normalized_type_map.values()))
            if missing:
                raise ValueError(
                    "LAMMPS type map is missing structure elements: " + ", ".join(missing)
                )

        type_map = {str(index): symbol for index, symbol in normalized_type_map.items()}
        reverse_map = {symbol: index for index, symbol in normalized_type_map.items()}
        masses = {
            str(index): float(Element(symbol).atomic_mass)
            for index, symbol in normalized_type_map.items()
        }

        generated = LammpsData.from_structure(
            structure,
            atom_style=atom_style,
            is_sort=False,
        )
        atoms = generated.atoms.copy()
        atoms["type"] = [reverse_map[site.specie.symbol] for site in structure]
        mass_table = pd.DataFrame(
            {"mass": [masses[str(index)] for index in normalized_type_map]},
            index=list(normalized_type_map),
        )
        remapped = LammpsData(
            generated.box,
            mass_table,
            atoms,
            velocities=generated.velocities,
            atom_style=atom_style,
        )
        remapped.write_file(str(path), distance=12)
        rendered = path.read_text(encoding="utf-8")
        section_header = "\nAtoms\n"
        if section_header not in rendered:
            raise ValueError("LAMMPS writer did not emit an Atoms section")
        path.write_text(
            rendered.replace(section_header, f"\nAtoms # {atom_style}\n", 1),
            encoding="utf-8",
        )
        return {
            "atom_style": atom_style,
            "type_map": type_map,
            "masses": masses,
            "contains_force_field": False,
            "cell_kind": "triclinic" if generated.box.tilt is not None else "orthogonal",
        }
