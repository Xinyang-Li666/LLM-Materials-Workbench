"""Data-driven scientific baselines for deterministic analyzers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Literal, cast

from pydantic import Field, field_validator, model_validator

from ..contracts.common import NonEmptyStr, StrictContract
from .elastic import (
    ElasticAnalysisParameters,
    ElasticObservation,
    ElasticTensorResult,
    Tensor6,
    Vector6,
    analyze_elastic_tensor,
)
from .models import TerminalStatus


class ElasticBaselineCase(StrictContract):
    case_id: NonEmptyStr
    description: NonEmptyStr
    source: NonEmptyStr
    source_kind: Literal["analytical", "manual_review", "published_open_data"]
    expected_trusted: bool
    stiffness_GPa: Tensor6
    residual_stress_GPa: Vector6
    strain_levels: Annotated[tuple[float, ...], Field(min_length=2)]
    omit_modes: tuple[Annotated[int, Field(ge=0, le=5)], ...]
    quadratic_response_GPa_per_strain2: float
    expected_metrics: dict[NonEmptyStr, float]
    absolute_tolerance: Annotated[float, Field(gt=0)]

    @field_validator("source")
    @classmethod
    def require_citable_source(cls, value: str) -> str:
        if not value.startswith(("analytical://", "review://", "open-data://")):
            raise ValueError("baseline source must use an approved provenance scheme")
        return value

    @field_validator("strain_levels")
    @classmethod
    def require_finite_unique_strains(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        if any(not math.isfinite(value) or value == 0 for value in values):
            raise ValueError("baseline strains must be finite and nonzero")
        if len(values) != len(set(values)):
            raise ValueError("baseline strains must be unique")
        return values

    @model_validator(mode="after")
    def validate_numeric_reference(self) -> ElasticBaselineCase:
        if len(self.stiffness_GPa) != 6 or any(len(row) != 6 for row in self.stiffness_GPa):
            raise ValueError("baseline stiffness tensor must be 6x6")
        values = (
            *(value for row in self.stiffness_GPa for value in row),
            *self.residual_stress_GPa,
            self.quadratic_response_GPa_per_strain2,
            self.absolute_tolerance,
            *self.expected_metrics.values(),
        )
        if any(not math.isfinite(value) for value in values):
            raise ValueError("baseline numeric values must be finite")
        if len(self.omit_modes) != len(set(self.omit_modes)):
            raise ValueError("omitted strain modes must be unique")
        if self.expected_trusted and not self.expected_metrics:
            raise ValueError("trusted baselines require independently calculated metrics")
        return self


class ElasticBaselineSuite(StrictContract):
    benchmark_version: NonEmptyStr
    cases: Annotated[tuple[ElasticBaselineCase, ...], Field(min_length=3)]

    @field_validator("cases")
    @classmethod
    def require_unique_cases(
        cls, values: tuple[ElasticBaselineCase, ...]
    ) -> tuple[ElasticBaselineCase, ...]:
        identifiers = [case.case_id for case in values]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("baseline case identifiers must be unique")
        return values


class ElasticBaselineOutcome(StrictContract):
    case_id: NonEmptyStr
    source: NonEmptyStr
    expected_trusted: bool
    actual_trusted: bool
    terminal_status: TerminalStatus
    failure_codes: tuple[NonEmptyStr, ...]
    maximum_absolute_metric_error: Annotated[float, Field(ge=0)]
    numeric_tolerance_passed: bool


class ElasticBenchmarkSummary(StrictContract):
    benchmark_version: NonEmptyStr
    total_cases: Annotated[int, Field(ge=1)]
    true_accepts: Annotated[int, Field(ge=0)]
    true_rejects: Annotated[int, Field(ge=0)]
    false_accepts: Annotated[int, Field(ge=0)]
    false_rejects: Annotated[int, Field(ge=0)]
    numeric_failures: Annotated[int, Field(ge=0)]
    passed: bool
    outcomes: tuple[ElasticBaselineOutcome, ...]


def evaluate_elastic_baseline_file(path: Path) -> ElasticBenchmarkSummary:
    suite = ElasticBaselineSuite.model_validate_json(path.read_text(encoding="utf-8"))
    outcomes = tuple(_evaluate_case(case) for case in suite.cases)
    true_accepts = sum(item.expected_trusted and item.actual_trusted for item in outcomes)
    true_rejects = sum(not item.expected_trusted and not item.actual_trusted for item in outcomes)
    false_accepts = sum(not item.expected_trusted and item.actual_trusted for item in outcomes)
    false_rejects = sum(item.expected_trusted and not item.actual_trusted for item in outcomes)
    numeric_failures = sum(not item.numeric_tolerance_passed for item in outcomes)
    return ElasticBenchmarkSummary(
        benchmark_version=suite.benchmark_version,
        total_cases=len(outcomes),
        true_accepts=true_accepts,
        true_rejects=true_rejects,
        false_accepts=false_accepts,
        false_rejects=false_rejects,
        numeric_failures=numeric_failures,
        passed=false_accepts == 0 and false_rejects == 0 and numeric_failures == 0,
        outcomes=outcomes,
    )


def _evaluate_case(case: ElasticBaselineCase) -> ElasticBaselineOutcome:
    observations = _observations(case)
    result = analyze_elastic_tensor(observations, ElasticAnalysisParameters())
    errors = tuple(
        abs(_metric_value(result, name) - expected)
        for name, expected in case.expected_metrics.items()
    )
    maximum_error = max(errors, default=0.0)
    return ElasticBaselineOutcome(
        case_id=case.case_id,
        source=case.source,
        expected_trusted=case.expected_trusted,
        actual_trusted=result.terminal_status is TerminalStatus.VERIFIED_RESULT,
        terminal_status=result.terminal_status,
        failure_codes=result.failure_codes,
        maximum_absolute_metric_error=maximum_error,
        numeric_tolerance_passed=maximum_error <= case.absolute_tolerance,
    )


def _observations(case: ElasticBaselineCase) -> tuple[ElasticObservation, ...]:
    observations: list[ElasticObservation] = []
    for mode in range(6):
        if mode in case.omit_modes:
            continue
        for strain in case.strain_levels:
            strain_vector = cast(
                Vector6, tuple(strain if column == mode else 0.0 for column in range(6))
            )
            stress = [
                case.residual_stress_GPa[row]
                + sum(
                    case.stiffness_GPa[row][column] * strain_vector[column] for column in range(6)
                )
                for row in range(6)
            ]
            stress[mode] += case.quadratic_response_GPa_per_strain2 * strain * strain
            observations.append(
                ElasticObservation(
                    task_id=f"{case.case_id}-{mode}-{strain:+.8g}",
                    engineering_strain=strain_vector,
                    stress_GPa=cast(Vector6, tuple(stress)),
                )
            )
    return tuple(observations)


def _metric_value(result: ElasticTensorResult, name: str) -> float:
    if name == "minimum_stiffness_eigenvalue_GPa":
        if not result.stiffness_eigenvalues_GPa:
            raise ValueError("baseline expected an unavailable stiffness eigenvalue")
        return min(result.stiffness_eigenvalues_GPa)
    allowed = {
        "voigt_bulk_modulus_GPa",
        "reuss_bulk_modulus_GPa",
        "hill_bulk_modulus_GPa",
        "voigt_shear_modulus_GPa",
        "reuss_shear_modulus_GPa",
        "hill_shear_modulus_GPa",
        "young_modulus_GPa",
        "poisson_ratio",
        "universal_anisotropy",
    }
    if name not in allowed:
        raise ValueError(f"unsupported elastic baseline metric: {name}")
    value = getattr(result, name)
    if value is None:
        raise ValueError(f"baseline expected an unavailable metric: {name}")
    return float(value)
