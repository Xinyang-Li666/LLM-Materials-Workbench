"""Auditable binding between a DeepMD file and its usage contract."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated

from pydantic import Field, model_validator

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from ..contracts.model import ModelFormat, ModelUsageContract


class ModelBindingError(ValueError):
    """Raised when a potential cannot safely satisfy its declared contract."""


class DPModelBinding(StrictContract):
    """Verified DeepMD model metadata needed to render LAMMPS input."""

    model_contract_id: NonEmptyStr
    model_ref: NonEmptyStr
    model_hash: Sha256Hex
    model_format: ModelFormat
    type_map: Annotated[dict[NonEmptyStr, int], Field(min_length=1)]
    lammps_type_ids: Annotated[dict[NonEmptyStr, int], Field(min_length=1)]
    atomic_masses: Annotated[dict[NonEmptyStr, float], Field(min_length=1)]
    pair_style: NonEmptyStr
    pair_coeff: NonEmptyStr
    supported_computes: tuple[NonEmptyStr, ...]
    software_constraints: tuple[NonEmptyStr, ...]
    temperature_range_K: tuple[float, float]
    pressure_range_GPa: tuple[float, float]

    @model_validator(mode="after")
    def validate_mapping_consistency(self) -> DPModelBinding:
        expected = {element: index + 1 for element, index in self.type_map.items()}
        if self.lammps_type_ids != expected:
            raise ValueError("LAMMPS type IDs must equal DeepMD indices plus one")
        if set(self.atomic_masses) != set(self.type_map):
            raise ValueError("atomic masses must cover the type map exactly")
        if any(not math.isfinite(mass) or mass <= 0 for mass in self.atomic_masses.values()):
            raise ValueError("atomic masses must be finite and positive")
        return self

    @classmethod
    def from_contract(
        cls,
        contract: ModelUsageContract,
        model_path: Path,
        *,
        atomic_masses: Mapping[str, float],
    ) -> DPModelBinding:
        """Verify the file and build the 0-based DeepMD to 1-based LAMMPS mapping."""
        if contract.model_format is not ModelFormat.DEEPMD:
            raise ModelBindingError("only DeepMD model contracts can be bound here")
        if not model_path.is_file():
            raise ModelBindingError(f"model file does not exist: {model_path}")

        actual_hash = _sha256_file(model_path)
        if actual_hash != contract.file_hash:
            raise ModelBindingError(
                f"model hash mismatch: contract={contract.file_hash}, actual={actual_hash}"
            )

        ordered_items = sorted(contract.type_map.items(), key=lambda item: item[1])
        indices = [index for _, index in ordered_items]
        if indices != list(range(len(indices))):
            raise ModelBindingError("DeepMD type_map must be contiguous and zero-based")

        mass_keys = set(atomic_masses)
        type_keys = set(contract.type_map)
        if mass_keys != type_keys:
            missing = sorted(type_keys - mass_keys)
            extra = sorted(mass_keys - type_keys)
            raise ModelBindingError(
                f"atomic masses must cover type_map exactly; missing={missing}, extra={extra}"
            )
        if any(not math.isfinite(mass) or mass <= 0 for mass in atomic_masses.values()):
            raise ModelBindingError("atomic masses must be finite and positive")

        ordered_type_map = dict(ordered_items)
        ordered_masses = {element: float(atomic_masses[element]) for element in ordered_type_map}
        return cls(
            model_contract_id=contract.model_id,
            model_ref=contract.file_ref,
            model_hash=actual_hash,
            model_format=contract.model_format,
            type_map=ordered_type_map,
            lammps_type_ids={element: index + 1 for element, index in ordered_items},
            atomic_masses=ordered_masses,
            pair_style=f"deepmd ../{model_path.name}",
            pair_coeff="* *",
            supported_computes=tuple(contract.supported_properties),
            software_constraints=(
                "LAMMPS built with the DeePMD-kit pair style",
                "DeePMD-kit compatible with the bound model format",
            ),
            temperature_range_K=(
                contract.temperature_range_K.minimum,
                contract.temperature_range_K.maximum,
            ),
            pressure_range_GPa=(
                contract.pressure_range_GPa.minimum,
                contract.pressure_range_GPa.maximum,
            ),
        )

    def validate_elements(self, elements: tuple[str, ...]) -> None:
        """Require every structure element to be covered by the model type map."""
        missing = sorted(set(elements) - set(self.type_map))
        if missing:
            raise ModelBindingError(f"elements not covered by model type_map: {missing}")

    def validate_state(self, *, temperature_K: float, pressure_GPa: float) -> None:
        """Check an intended state point against the user-approved model boundary."""
        self._validate_range("temperature", temperature_K, self.temperature_range_K, "K")
        self._validate_range("pressure", pressure_GPa, self.pressure_range_GPa, "GPa")

    @staticmethod
    def _validate_range(name: str, value: float, bounds: tuple[float, float], unit: str) -> None:
        if not math.isfinite(value) or not bounds[0] <= value <= bounds[1]:
            raise ModelBindingError(
                f"{name} {value} {unit} is outside model range [{bounds[0]}, {bounds[1]}]"
            )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
