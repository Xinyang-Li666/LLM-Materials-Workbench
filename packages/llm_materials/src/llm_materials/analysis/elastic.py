"""Deterministic finite-strain elastic tensor fitting and quality gates."""

from __future__ import annotations

import math
from typing import Annotated, Self, TypedDict

from pydantic import Field, field_validator, model_validator
from pymatgen.core.structure import Structure

from ..contracts.common import NonEmptyStr, StrictContract
from .models import TerminalStatus
from .symmetry import (
    ElasticSymmetryError,
    ElasticSymmetryParameters,
    project_elastic_tensor,
)

Vector6 = tuple[float, float, float, float, float, float]
Tensor6 = tuple[tuple[float, ...], ...]


class _ModuliValues(TypedDict):
    voigt_bulk_modulus_GPa: float | None
    reuss_bulk_modulus_GPa: float | None
    hill_bulk_modulus_GPa: float | None
    voigt_shear_modulus_GPa: float | None
    reuss_shear_modulus_GPa: float | None
    hill_shear_modulus_GPa: float | None
    young_modulus_GPa: float | None
    poisson_ratio: float | None
    universal_anisotropy: float | None


class ElasticObservation(StrictContract):
    task_id: NonEmptyStr
    engineering_strain: Vector6
    stress_GPa: Vector6

    @field_validator("engineering_strain", "stress_GPa")
    @classmethod
    def require_finite_components(cls, values: Vector6) -> Vector6:
        if any(not math.isfinite(value) for value in values):
            raise ValueError("elastic observation components must be finite")
        return values

    @classmethod
    def from_lammps_pressure_bar(
        cls,
        *,
        task_id: str,
        engineering_strain: Vector6,
        pressure_bar: Vector6,
    ) -> Self:
        stress = tuple(-value * 1.0e-4 for value in pressure_bar)
        return cls(
            task_id=task_id,
            engineering_strain=engineering_strain,
            stress_GPa=(stress[0], stress[1], stress[2], stress[3], stress[4], stress[5]),
        )


class ElasticAnalysisParameters(StrictContract):
    max_condition_number: Annotated[float, Field(gt=1)] = 1.0e6
    max_relative_fit_residual: Annotated[float, Field(gt=0)] = 0.02
    max_positive_negative_asymmetry: Annotated[float, Field(gt=0)] = 0.05
    stability_eigenvalue_tolerance_GPa: Annotated[float, Field(ge=0)] = 1.0e-8
    external_pressure_GPa: float = 0.0
    stability_correction: NonEmptyStr | None = None
    crystal_symmetry: ElasticSymmetryParameters = Field(default_factory=ElasticSymmetryParameters)

    @field_validator("external_pressure_GPa")
    @classmethod
    def require_finite_pressure(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("external pressure must be finite")
        return value


class ElasticTensorResult(StrictContract):
    terminal_status: TerminalStatus
    raw_tensor_GPa: Tensor6
    symmetrized_tensor_GPa: Tensor6
    residual_stress_GPa: tuple[float, ...]
    fit_rmse_GPa: float | None
    relative_fit_residual: float | None
    condition_number: float | None
    positive_negative_asymmetry: float | None
    stiffness_eigenvalues_GPa: tuple[float, ...]
    stability_passed: bool | None
    voigt_bulk_modulus_GPa: float | None
    reuss_bulk_modulus_GPa: float | None
    hill_bulk_modulus_GPa: float | None
    voigt_shear_modulus_GPa: float | None
    reuss_shear_modulus_GPa: float | None
    hill_shear_modulus_GPa: float | None
    young_modulus_GPa: float | None
    poisson_ratio: float | None
    universal_anisotropy: float | None
    failure_codes: tuple[NonEmptyStr, ...]
    crystal_system: NonEmptyStr | None = None
    space_group_symbol: NonEmptyStr | None = None
    space_group_number: int | None = None
    symmetry_projected_tensor_GPa: Tensor6 = ()
    symmetry_projection_relative_deviation: float | None = None
    independent_constants_GPa: dict[NonEmptyStr, float] = Field(default_factory=dict)
    strain_pair_diagnostics: tuple[StrainPairDiagnostic, ...] = ()

    @model_validator(mode="after")
    def verified_result_has_no_failures(self) -> ElasticTensorResult:
        if self.terminal_status is TerminalStatus.VERIFIED_RESULT and self.failure_codes:
            raise ValueError("verified elastic result cannot contain failure codes")
        return self


class StrainPairDiagnostic(StrictContract):
    mode: Annotated[int, Field(ge=0, le=5)]
    amplitude: Annotated[float, Field(gt=0)]
    positive_task_id: str | None
    negative_task_id: str | None
    asymmetry: float | None


def analyze_elastic_tensor(
    observations: tuple[ElasticObservation, ...],
    parameters: ElasticAnalysisParameters,
    *,
    equilibrium_structure: Structure | None = None,
) -> ElasticTensorResult:
    if len({item.task_id for item in observations}) != len(observations):
        return _empty_result("DUPLICATE_TASK_ID")
    if len({item.engineering_strain for item in observations}) != len(observations):
        return _empty_result("DUPLICATE_STRAIN_POINT")
    missing_modes = [
        mode
        for mode in range(6)
        if not any(abs(item.engineering_strain[mode]) > 1.0e-15 for item in observations)
    ]
    if missing_modes or len(observations) < 7:
        return _empty_result("MISSING_STRAIN_MODE")

    design = [[1.0, *item.engineering_strain] for item in observations]
    normal = _matmul_transpose(design)
    try:
        coefficients = tuple(
            _solve(
                normal,
                _transpose_product(design, [item.stress_GPa[row] for item in observations]),
            )
            for row in range(6)
        )
    except ValueError:
        return _empty_result("RANK_DEFICIENT_STRAIN_DESIGN")

    residual_stress = tuple(row[0] for row in coefficients)
    raw = tuple(tuple(row[column + 1] for column in range(6)) for row in coefficients)
    symmetrized = tuple(
        tuple((raw[row][column] + raw[column][row]) / 2.0 for column in range(6))
        for row in range(6)
    )
    residual_values: list[float] = []
    response_values: list[float] = []
    for item in observations:
        for row in range(6):
            predicted = residual_stress[row] + sum(
                raw[row][column] * item.engineering_strain[column] for column in range(6)
            )
            residual_values.append(item.stress_GPa[row] - predicted)
            response_values.append(item.stress_GPa[row] - residual_stress[row])
    rmse = math.sqrt(math.fsum(value * value for value in residual_values) / len(residual_values))
    response_rms = math.sqrt(
        math.fsum(value * value for value in response_values) / len(response_values)
    )
    relative_residual = rmse / response_rms if response_rms > 0 else 0.0
    condition = _strain_condition_number(observations)
    pair_diagnostics = _strain_pair_diagnostics(observations, residual_stress)
    evaluated = [item.asymmetry for item in pair_diagnostics if item.asymmetry is not None]
    asymmetry = max(evaluated, default=None)
    incomplete_pairs = (
        {item.mode for item in pair_diagnostics} != set(range(6))
        or any(item.asymmetry is None for item in pair_diagnostics)
        or any(
            sum(abs(value) > 1e-15 for value in item.engineering_strain) > 1
            for item in observations
        )
    )
    failures: set[str] = set()
    if incomplete_pairs:
        failures.add("INCOMPLETE_STRAIN_PAIRS")
    if condition > parameters.max_condition_number:
        failures.add("ILL_CONDITIONED_FIT")
    if relative_residual > parameters.max_relative_fit_residual:
        failures.add("NONLINEAR_RESPONSE")
    if asymmetry is not None and asymmetry > parameters.max_positive_negative_asymmetry:
        failures.add("POSITIVE_NEGATIVE_ASYMMETRY")

    projected: Tensor6 = ()
    projection_deviation: float | None = None
    crystal_system: str | None = None
    space_group_symbol: str | None = None
    space_group_number: int | None = None
    independent_constants: dict[str, float] = {}
    symmetry_inconclusive = False
    decision_tensor = symmetrized
    if parameters.crystal_symmetry.required:
        if equilibrium_structure is None:
            failures.add("CRYSTAL_STRUCTURE_REQUIRED")
            symmetry_inconclusive = True
        else:
            try:
                symmetry = project_elastic_tensor(
                    symmetrized,
                    equilibrium_structure,
                    parameters.crystal_symmetry,
                )
            except ElasticSymmetryError as error:
                failures.add(error.code)
                symmetry_inconclusive = True
            else:
                projected = symmetry.projected_tensor_GPa
                projection_deviation = symmetry.relative_projection_deviation
                crystal_system = symmetry.crystal_system
                space_group_symbol = symmetry.space_group_symbol
                space_group_number = symmetry.space_group_number
                independent_constants = dict(symmetry.independent_constants_GPa)
                decision_tensor = projected
                if (
                    projection_deviation
                    > parameters.crystal_symmetry.max_relative_projection_deviation
                ):
                    failures.add("CRYSTAL_SYMMETRY_DEVIATION")

    eigenvalues = tuple(sorted(_symmetric_eigenvalues(decision_tensor)))

    pressure_requires_correction = (
        not math.isclose(parameters.external_pressure_GPa, 0.0, abs_tol=1.0e-12)
        and parameters.stability_correction is None
    )
    if pressure_requires_correction:
        failures.add("STABILITY_CORRECTION_REQUIRED")
        stability_passed: bool | None = None
    elif symmetry_inconclusive:
        stability_passed = None
    else:
        stability_passed = min(eigenvalues) > parameters.stability_eigenvalue_tolerance_GPa
        if not stability_passed:
            failures.add("MECHANICALLY_UNSTABLE")

    moduli = _empty_moduli()
    if stability_passed:
        moduli = _polycrystalline_moduli(decision_tensor)

    if pressure_requires_correction:
        terminal = TerminalStatus.USER_DECISION_REQUIRED
    elif symmetry_inconclusive or incomplete_pairs:
        terminal = TerminalStatus.INCONCLUSIVE
    elif failures:
        terminal = TerminalStatus.PROVISIONAL_RESULT
    else:
        terminal = TerminalStatus.VERIFIED_RESULT
    return ElasticTensorResult(
        terminal_status=terminal,
        raw_tensor_GPa=raw,
        symmetrized_tensor_GPa=symmetrized,
        residual_stress_GPa=residual_stress,
        fit_rmse_GPa=rmse,
        relative_fit_residual=relative_residual,
        condition_number=condition,
        positive_negative_asymmetry=asymmetry,
        stiffness_eigenvalues_GPa=eigenvalues,
        stability_passed=stability_passed,
        failure_codes=tuple(sorted(failures)),
        crystal_system=crystal_system,
        space_group_symbol=space_group_symbol,
        space_group_number=space_group_number,
        symmetry_projected_tensor_GPa=projected,
        symmetry_projection_relative_deviation=projection_deviation,
        independent_constants_GPa=independent_constants,
        strain_pair_diagnostics=pair_diagnostics,
        **moduli,
    )


def _empty_result(failure_code: str) -> ElasticTensorResult:
    return ElasticTensorResult(
        terminal_status=TerminalStatus.INCONCLUSIVE,
        raw_tensor_GPa=(),
        symmetrized_tensor_GPa=(),
        residual_stress_GPa=(),
        fit_rmse_GPa=None,
        relative_fit_residual=None,
        condition_number=None,
        positive_negative_asymmetry=None,
        stiffness_eigenvalues_GPa=(),
        stability_passed=None,
        failure_codes=(failure_code,),
        **_empty_moduli(),
    )


def _empty_moduli() -> _ModuliValues:
    return {
        "voigt_bulk_modulus_GPa": None,
        "reuss_bulk_modulus_GPa": None,
        "hill_bulk_modulus_GPa": None,
        "voigt_shear_modulus_GPa": None,
        "reuss_shear_modulus_GPa": None,
        "hill_shear_modulus_GPa": None,
        "young_modulus_GPa": None,
        "poisson_ratio": None,
        "universal_anisotropy": None,
    }


def _polycrystalline_moduli(tensor: Tensor6) -> _ModuliValues:
    c11, c22, c33 = tensor[0][0], tensor[1][1], tensor[2][2]
    c12, c13, c23 = tensor[0][1], tensor[0][2], tensor[1][2]
    c44, c55, c66 = tensor[3][3], tensor[4][4], tensor[5][5]
    bulk_voigt = (c11 + c22 + c33 + 2.0 * (c12 + c13 + c23)) / 9.0
    shear_voigt = (c11 + c22 + c33 - c12 - c13 - c23 + 3.0 * (c44 + c55 + c66)) / 15.0
    compliance = _inverse(tensor)
    s11, s22, s33 = compliance[0][0], compliance[1][1], compliance[2][2]
    s12, s13, s23 = compliance[0][1], compliance[0][2], compliance[1][2]
    s44, s55, s66 = compliance[3][3], compliance[4][4], compliance[5][5]
    bulk_reuss = 1.0 / (s11 + s22 + s33 + 2.0 * (s12 + s13 + s23))
    shear_reuss = 15.0 / (
        4.0 * (s11 + s22 + s33) - 4.0 * (s12 + s13 + s23) + 3.0 * (s44 + s55 + s66)
    )
    bulk_hill = (bulk_voigt + bulk_reuss) / 2.0
    shear_hill = (shear_voigt + shear_reuss) / 2.0
    denominator = 3.0 * bulk_hill + shear_hill
    young = 9.0 * bulk_hill * shear_hill / denominator
    poisson = (3.0 * bulk_hill - 2.0 * shear_hill) / (2.0 * denominator)
    anisotropy = 5.0 * shear_voigt / shear_reuss + bulk_voigt / bulk_reuss - 6.0
    return {
        "voigt_bulk_modulus_GPa": bulk_voigt,
        "reuss_bulk_modulus_GPa": bulk_reuss,
        "hill_bulk_modulus_GPa": bulk_hill,
        "voigt_shear_modulus_GPa": shear_voigt,
        "reuss_shear_modulus_GPa": shear_reuss,
        "hill_shear_modulus_GPa": shear_hill,
        "young_modulus_GPa": young,
        "poisson_ratio": poisson,
        "universal_anisotropy": anisotropy,
    }


def _strain_pair_diagnostics(
    observations: tuple[ElasticObservation, ...], residual: tuple[float, ...]
) -> tuple[StrainPairDiagnostic, ...]:
    grouped: dict[tuple[int, float], dict[int, ElasticObservation]] = {}
    for item in observations:
        active = [
            index for index, value in enumerate(item.engineering_strain) if abs(value) > 1e-15
        ]
        if len(active) != 1:
            continue
        mode = active[0]
        strain = item.engineering_strain[mode]
        grouped.setdefault((mode, abs(strain)), {})[1 if strain > 0 else -1] = item
    diagnostics: list[StrainPairDiagnostic] = []
    for (mode, amplitude), pair in sorted(grouped.items()):
        if set(pair) != {-1, 1}:
            diagnostics.append(
                StrainPairDiagnostic(
                    mode=mode,
                    amplitude=amplitude,
                    positive_task_id=pair[1].task_id if 1 in pair else None,
                    negative_task_id=pair[-1].task_id if -1 in pair else None,
                    asymmetry=None,
                )
            )
            continue
        positive = pair[1].stress_GPa
        negative = pair[-1].stress_GPa
        numerator = math.sqrt(
            math.fsum((positive[i] + negative[i] - 2.0 * residual[i]) ** 2 for i in range(6))
        )
        denominator = math.sqrt(
            math.fsum((positive[i] - residual[i]) ** 2 for i in range(6))
        ) + math.sqrt(math.fsum((negative[i] - residual[i]) ** 2 for i in range(6)))
        diagnostics.append(
            StrainPairDiagnostic(
                mode=mode,
                amplitude=amplitude,
                positive_task_id=pair[1].task_id,
                negative_task_id=pair[-1].task_id,
                asymmetry=numerator / denominator if denominator > 0 else 0.0,
            )
        )
    return tuple(diagnostics)


def _strain_condition_number(observations: tuple[ElasticObservation, ...]) -> float:
    means = tuple(
        math.fsum(item.engineering_strain[column] for item in observations) / len(observations)
        for column in range(6)
    )
    gram = tuple(
        tuple(
            math.fsum(
                (item.engineering_strain[row] - means[row])
                * (item.engineering_strain[column] - means[column])
                for item in observations
            )
            for column in range(6)
        )
        for row in range(6)
    )
    eigenvalues = _symmetric_eigenvalues(gram)
    largest = max(eigenvalues)
    smallest = min(eigenvalues)
    if smallest <= largest * 1.0e-14:
        return math.inf
    return math.sqrt(largest / smallest)


def _matmul_transpose(design: list[list[float]]) -> list[list[float]]:
    width = len(design[0])
    return [
        [math.fsum(row[i] * row[j] for row in design) for j in range(width)] for i in range(width)
    ]


def _transpose_product(design: list[list[float]], values: list[float]) -> list[float]:
    return [
        math.fsum(row[column] * value for row, value in zip(design, values, strict=True))
        for column in range(len(design[0]))
    ]


def _solve(matrix: list[list[float]] | Tensor6, vector: list[float]) -> tuple[float, ...]:
    size = len(vector)
    augmented = [list(matrix[row]) + [vector[row]] for row in range(size)]
    scale = max(abs(value) for row in matrix for value in row)
    tolerance = max(scale * 1.0e-14, 1.0e-15)
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) <= tolerance:
            raise ValueError("singular matrix")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        augmented[column] = [value / pivot_value for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                current - factor * pivot_current
                for current, pivot_current in zip(augmented[row], augmented[column], strict=True)
            ]
    return tuple(augmented[row][-1] for row in range(size))


def _inverse(matrix: Tensor6) -> Tensor6:
    size = len(matrix)
    columns = tuple(
        _solve(matrix, [1.0 if row == column else 0.0 for row in range(size)])
        for column in range(size)
    )
    return tuple(tuple(columns[column][row] for column in range(size)) for row in range(size))


def _symmetric_eigenvalues(matrix: Tensor6) -> tuple[float, ...]:
    size = len(matrix)
    work = [list(row) for row in matrix]
    for _ in range(100 * size * size):
        row, column = max(
            ((i, j) for i in range(size) for j in range(i + 1, size)),
            key=lambda item: abs(work[item[0]][item[1]]),
        )
        if abs(work[row][column]) < 1.0e-12:
            break
        angle = 0.5 * math.atan2(2.0 * work[row][column], work[column][column] - work[row][row])
        cosine, sine = math.cos(angle), math.sin(angle)
        old_row, old_column = work[row][row], work[column][column]
        off_diagonal = work[row][column]
        work[row][row] = (
            cosine * cosine * old_row
            - 2.0 * sine * cosine * off_diagonal
            + sine * sine * old_column
        )
        work[column][column] = (
            sine * sine * old_row
            + 2.0 * sine * cosine * off_diagonal
            + cosine * cosine * old_column
        )
        work[row][column] = work[column][row] = 0.0
        for index in range(size):
            if index in {row, column}:
                continue
            row_value, column_value = work[index][row], work[index][column]
            work[index][row] = work[row][index] = cosine * row_value - sine * column_value
            work[index][column] = work[column][index] = sine * row_value + cosine * column_value
    return tuple(work[index][index] for index in range(size))
