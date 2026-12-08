"""Crystal-symmetry projection for fitted elastic tensors via pymatgen."""

from __future__ import annotations

import math
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, field_validator
from pymatgen.analysis.elasticity.elastic import ElasticTensor
from pymatgen.core.structure import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from ..contracts.common import NonEmptyStr, StrictContract

Tensor6 = tuple[tuple[float, ...], ...]
_VOIGT_COMPONENTS = tuple(
    (row, column) for row in range(6) for column in range(row, 6)
)


class ElasticSymmetryError(ValueError):
    """A stable, diagnosable symmetry-projection failure."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


class ElasticSymmetryParameters(StrictContract):
    required: bool = False
    symprec_A: Annotated[float, Field(gt=0)] = 0.01
    max_relative_projection_deviation: Annotated[float, Field(ge=0)] = 0.05

    @field_validator("symprec_A", "max_relative_projection_deviation")
    @classmethod
    def require_finite_values(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("elastic symmetry parameters must be finite")
        return value


class ElasticSymmetryResult(StrictContract):
    crystal_system: NonEmptyStr
    space_group_symbol: NonEmptyStr
    space_group_number: Annotated[int, Field(ge=1, le=230)]
    projected_tensor_GPa: Tensor6
    relative_projection_deviation: Annotated[float, Field(ge=0)]
    independent_constants_GPa: dict[NonEmptyStr, float]
    stiffness_eigenvalues_GPa: tuple[float, ...]


def project_elastic_tensor(
    tensor_GPa: Tensor6,
    structure: Structure,
    parameters: ElasticSymmetryParameters,
) -> ElasticSymmetryResult:
    """Project a symmetric Voigt tensor onto the structure's crystal symmetry."""
    matrix = _validated_matrix(tensor_GPa)
    try:
        analyzer = SpacegroupAnalyzer(structure, symprec=parameters.symprec_A)
        crystal_system = analyzer.get_crystal_system()
        space_group_symbol = analyzer.get_space_group_symbol()
        space_group_number = analyzer.get_space_group_number()
        fitted = ElasticTensor.from_voigt(matrix).fit_to_structure(
            structure, symprec=parameters.symprec_A
        )
        projected_native = np.asarray(fitted.voigt, dtype=float)
        projected_ieee = np.asarray(
            fitted.convert_to_ieee(structure, initial_fit=False).voigt,
            dtype=float,
        )
        independent = _independent_constants(structure, parameters)
    except Exception as error:
        raise ElasticSymmetryError(
            "CRYSTAL_SYMMETRY_PROJECTION_FAILED", str(error)
        ) from error

    if not np.isfinite(projected_native).all() or not np.isfinite(projected_ieee).all():
        raise ElasticSymmetryError(
            "CRYSTAL_SYMMETRY_NONFINITE", "projected tensor contains non-finite values"
        )
    denominator = float(np.linalg.norm(matrix))
    difference = float(np.linalg.norm(projected_native - matrix))
    relative_deviation = difference / denominator if denominator > 0.0 else difference
    eigenvalues = tuple(float(value) for value in np.linalg.eigvalsh(projected_ieee))
    tensor = _to_tensor6(projected_ieee)
    return ElasticSymmetryResult(
        crystal_system=crystal_system,
        space_group_symbol=space_group_symbol,
        space_group_number=space_group_number,
        projected_tensor_GPa=tensor,
        relative_projection_deviation=relative_deviation,
        independent_constants_GPa={
            label: float(projected_ieee[row, column])
            for label, (row, column) in independent.items()
        },
        stiffness_eigenvalues_GPa=eigenvalues,
    )


def _validated_matrix(tensor: Tensor6) -> NDArray[np.float64]:
    if len(tensor) != 6 or any(len(row) != 6 for row in tensor):
        raise ElasticSymmetryError(
            "INVALID_ELASTIC_TENSOR", "elastic tensor must be a 6 by 6 matrix"
        )
    matrix = np.asarray(tensor, dtype=float)
    if not np.isfinite(matrix).all():
        raise ElasticSymmetryError(
            "INVALID_ELASTIC_TENSOR", "elastic tensor must contain finite values"
        )
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1.0e-10):
        raise ElasticSymmetryError(
            "INVALID_ELASTIC_TENSOR", "crystal projection requires a symmetric tensor"
        )
    return matrix


def _independent_constants(
    structure: Structure,
    parameters: ElasticSymmetryParameters,
) -> dict[str, tuple[int, int]]:
    columns = []
    for source_row, source_column in _VOIGT_COMPONENTS:
        basis = np.zeros((6, 6), dtype=float)
        basis[source_row, source_column] = 1.0
        basis[source_column, source_row] = 1.0
        fitted = ElasticTensor.from_voigt(basis).fit_to_structure(
            structure, symprec=parameters.symprec_A
        )
        ieee = np.asarray(
            fitted.convert_to_ieee(structure, initial_fit=False).voigt,
            dtype=float,
        )
        columns.append([ieee[row, column] for row, column in _VOIGT_COMPONENTS])
    projection = np.asarray(columns, dtype=float).T
    selected: dict[str, tuple[int, int]] = {}
    rows: list[NDArray[np.float64]] = []
    rank = 0
    for index, component in enumerate(_VOIGT_COMPONENTS):
        candidate = [*rows, projection[index]]
        candidate_rank = int(np.linalg.matrix_rank(np.asarray(candidate), tol=1.0e-9))
        if candidate_rank <= rank:
            continue
        rows.append(projection[index])
        rank = candidate_rank
        row, column = component
        selected[f"C{row + 1}{column + 1}"] = component
    expected_rank = int(np.linalg.matrix_rank(projection, tol=1.0e-9))
    if rank == 0 or rank != expected_rank:
        raise ElasticSymmetryError(
            "CRYSTAL_SYMMETRY_RANK_FAILED", "could not identify independent Voigt coordinates"
        )
    return selected


def _to_tensor6(matrix: NDArray[np.float64]) -> Tensor6:
    return tuple(tuple(float(value) for value in row) for row in matrix)
