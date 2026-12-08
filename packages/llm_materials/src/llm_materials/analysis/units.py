"""Explicit conversion of supported simulation quantities to analysis units."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import field_validator

from ..contracts.common import NonEmptyStr, StrictContract

Dimension = Literal["time", "length", "energy", "volume", "pressure"]

_CONVERSIONS: dict[str, dict[str, tuple[float, str]]] = {
    "time": {"fs": (1.0e-3, "ps"), "ps": (1.0, "ps"), "ns": (1.0e3, "ps")},
    "length": {
        "angstrom": (1.0, "angstrom"),
        "nm": (10.0, "angstrom"),
        "m": (1.0e10, "angstrom"),
    },
    "energy": {"eV": (1.0, "eV"), "J": (1.0 / 1.602176634e-19, "eV")},
    "volume": {
        "angstrom^3": (1.0, "angstrom^3"),
        "nm^3": (1.0e3, "angstrom^3"),
        "m^3": (1.0e30, "angstrom^3"),
    },
    "pressure": {"bar": (1.0e-4, "GPa"), "GPa": (1.0, "GPa"), "Pa": (1.0e-9, "GPa")},
}


class ConvertedQuantity(StrictContract):
    dimension: NonEmptyStr
    raw_value: float
    raw_unit: NonEmptyStr
    standard_value: float
    standard_unit: NonEmptyStr

    @field_validator("raw_value", "standard_value")
    @classmethod
    def require_finite_values(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("converted quantity values must be finite")
        return value


def convert_quantity(value: float, *, unit: str, dimension: str) -> ConvertedQuantity:
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError("quantity value must be a finite number")
    try:
        factor, standard_unit = _CONVERSIONS[dimension][unit]
    except KeyError as exc:
        raise ValueError(f"unsupported {dimension} unit: {unit}") from exc
    return ConvertedQuantity(
        dimension=dimension,
        raw_value=value,
        raw_unit=unit,
        standard_value=value * factor,
        standard_unit=standard_unit,
    )
