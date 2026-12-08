"""Explicit Materials Project source mapping for configurable elastic projects."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Annotated, Any, Literal, Protocol

from pydantic import Field, field_validator

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract


class _Collector(Protocol):
    def execute(self, operation: Callable[[Any], Any]) -> Any: ...


class ElasticMPRecord(StrictContract):
    material_key: NonEmptyStr
    material_id: NonEmptyStr
    formula: NonEmptyStr
    composition: dict[NonEmptyStr, float]
    crystal_system: NonEmptyStr | None = None
    theoretical: bool | None = None
    energy_above_hull_eV_per_atom: float
    structure_hash: Sha256Hex
    structure: Any


class MPElasticReference(StrictContract):
    material_id: NonEmptyStr
    composition: dict[NonEmptyStr, float]
    crystal_system: NonEmptyStr
    method: NonEmptyStr
    temperature_K: float
    pressure_GPa: float
    value_GPa: Annotated[float, Field(gt=0)]
    quality: Literal["reviewed", "warning", "unknown"]
    source_ref: NonEmptyStr


class ElasticReferenceComparison(StrictContract):
    status: Literal["comparable", "context_only", "unavailable"]
    relative_error_percent: float | None
    reasons: tuple[NonEmptyStr, ...]
    source_ref: NonEmptyStr | None


def compare_mp_elastic_reference(
    structure: ElasticMPRecord,
    reference: MPElasticReference | None,
    *,
    approved_reference_method: str,
    crystal_system: str,
    temperature_K: float,
    pressure_GPa: float,
    computed_value_GPa: float,
) -> ElasticReferenceComparison:
    if reference is None:
        return ElasticReferenceComparison(
            status="unavailable",
            relative_error_percent=None,
            reasons=("no numeric MP elastic reference was supplied",),
            source_ref=None,
        )
    reasons: list[str] = []
    if reference.material_id != structure.material_id:
        reasons.append("material_id_mismatch")
    if not _same_ratio(reference.composition, structure.composition):
        reasons.append("composition_mismatch")
    if (
        structure.crystal_system is None
        or reference.crystal_system.lower() != structure.crystal_system.lower()
        or reference.crystal_system.lower() != crystal_system.lower()
    ):
        reasons.append("crystal_system_mismatch_or_unknown")
    if reference.method != approved_reference_method:
        reasons.append("reference_method_mismatch")
    if reference.quality != "reviewed":
        reasons.append("reference_quality_not_reviewed")
    if not math.isclose(reference.temperature_K, temperature_K, abs_tol=1e-6):
        reasons.append("temperature_mismatch")
    if not math.isclose(reference.pressure_GPa, pressure_GPa, abs_tol=1e-6):
        reasons.append("pressure_mismatch")
    if not math.isfinite(computed_value_GPa):
        reasons.append("computed_value_nonfinite")
    if reasons:
        return ElasticReferenceComparison(
            status="context_only",
            relative_error_percent=None,
            reasons=tuple(reasons),
            source_ref=reference.source_ref,
        )
    return ElasticReferenceComparison(
        status="comparable",
        relative_error_percent=(
            100.0 * abs(computed_value_GPa - reference.value_GPa) / reference.value_GPa
        ),
        reasons=(),
        source_ref=reference.source_ref,
    )


class ElasticMPTarget(StrictContract):
    material_key: NonEmptyStr
    formula: NonEmptyStr
    composition: dict[NonEmptyStr, Annotated[float, Field(gt=0, allow_inf_nan=False)]]
    material_id: NonEmptyStr | None = None
    crystal_system: NonEmptyStr | None = None

    @field_validator("composition")
    @classmethod
    def require_composition(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("target composition must be nonempty")
        return value


class ElasticMPSource:
    """Query explicitly approved targets through an existing LLM-MatGen collector."""

    def __init__(
        self,
        collector: _Collector,
        *,
        structure_hasher: Callable[[Any], str],
    ) -> None:
        self._collector = collector
        self._structure_hasher = structure_hasher

    def collect(self, targets: tuple[ElasticMPTarget, ...]) -> tuple[ElasticMPRecord, ...]:
        if not targets or len({item.material_key for item in targets}) != len(targets):
            raise ValueError("MP targets must contain nonempty unique material keys")
        records: list[ElasticMPRecord] = []
        for target in sorted(targets, key=lambda item: item.material_key):
            key, formula, composition = target.material_key, target.formula, target.composition
            documents = self._query(formula)
            exact = [item for item in documents if _same_ratio(_composition(item), composition)]
            if target.material_id is not None:
                exact = [item for item in exact if _material_id(item) == target.material_id]
            if target.crystal_system is not None:
                exact = [
                    item for item in exact if _crystal_system(item) == target.crystal_system.lower()
                ]
            if not exact:
                raise ValueError(f"no exact Materials Project composition for {formula}")
            ranked = sorted(exact, key=lambda item: (_hull(item), _material_id(item)))
            minimum = _hull(ranked[0])
            tied = [item for item in ranked if math.isclose(_hull(item), minimum, abs_tol=1e-12)]
            if len(tied) != 1:
                raise ValueError(f"ambiguous stable Materials Project result for {formula}")
            selected = tied[0]
            structure = _field(selected, "structure")
            if structure is None:
                raise ValueError(f"Materials Project structure is missing for {formula}")
            records.append(
                ElasticMPRecord(
                    material_key=key,
                    material_id=_material_id(selected),
                    formula=formula,
                    composition=_composition(selected),
                    crystal_system=_crystal_system(selected),
                    theoretical=_field(selected, "theoretical"),
                    energy_above_hull_eV_per_atom=minimum,
                    structure_hash=self._structure_hasher(structure),
                    structure=structure,
                )
            )
        return tuple(records)

    def _query(self, formula: str) -> list[Any]:
        fields = [
            "material_id",
            "composition_reduced",
            "energy_above_hull",
            "structure",
            "symmetry",
            "theoretical",
        ]
        return list(
            self._collector.execute(
                lambda client: list(
                    client.materials.summary.search(
                        formula=formula,
                        deprecated=False,
                        include_gnome=False,
                        fields=fields,
                        chunk_size=100,
                        num_chunks=None,
                    )
                )
            )
        )


def _field(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)


def _crystal_system(value: Any) -> str | None:
    symmetry = _field(value, "symmetry")
    raw = _field(symmetry, "crystal_system") if symmetry is not None else None
    if raw is None:
        return None
    normalized = str(getattr(raw, "value", raw)).split(".")[-1].strip().lower()
    return normalized or None


def _material_id(value: Any) -> str:
    material_id = _field(value, "material_id")
    if not isinstance(material_id, str) or not material_id.strip():
        raise ValueError("Materials Project result has no material ID")
    return material_id


def _hull(value: Any) -> float:
    try:
        result = float(_field(value, "energy_above_hull"))
    except (TypeError, ValueError) as error:
        raise ValueError("Materials Project result has invalid hull energy") from error
    if not math.isfinite(result):
        raise ValueError("Materials Project result has invalid hull energy")
    return result


def _composition(value: Any) -> dict[str, float]:
    composition = _field(value, "composition_reduced")
    if hasattr(composition, "as_dict"):
        composition = composition.as_dict()
    if not isinstance(composition, Mapping):
        raise ValueError("Materials Project result has invalid composition")
    try:
        result = {str(key): float(amount) for key, amount in composition.items()}
    except (TypeError, ValueError) as error:
        raise ValueError("Materials Project result has invalid composition") from error
    if not result or any(not math.isfinite(amount) or amount <= 0 for amount in result.values()):
        raise ValueError("Materials Project result has invalid composition")
    return result


def _same_ratio(actual: Mapping[str, float], expected: Mapping[str, float]) -> bool:
    if set(actual) != set(expected):
        return False
    actual_total = sum(actual.values())
    expected_total = sum(expected.values())
    return all(
        math.isclose(
            actual[element] / actual_total,
            expected[element] / expected_total,
            rel_tol=0.0,
            abs_tol=1e-10,
        )
        for element in expected
    )
