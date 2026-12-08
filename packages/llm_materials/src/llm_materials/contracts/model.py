"""Usage boundary for a user-provided interatomic potential."""

from enum import StrEnum
from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator

from .common import FractionRange, NonEmptyStr, NumericRange, Sha256Hex, StrictContract


class ModelFormat(StrEnum):
    DEEPMD = "deepmd"


class ModelSource(StrEnum):
    USER_PROVIDED = "user_provided"
    PUBLIC_REPOSITORY = "public_repository"


class DistributionPolicy(StrEnum):
    PRIVATE = "private"
    RESTRICTED = "restricted"
    REDISTRIBUTABLE = "redistributable"


class ModelUsageContract(StrictContract):
    """Scientific and legal bounds within which a model may be used."""

    model_id: NonEmptyStr
    file_ref: NonEmptyStr
    file_hash: Sha256Hex
    model_format: ModelFormat
    type_map: Annotated[dict[NonEmptyStr, int], Field(min_length=1)]
    material_scope: Annotated[list[NonEmptyStr], Field(min_length=1)]
    composition_ranges: Annotated[dict[NonEmptyStr, FractionRange], Field(min_length=1)]
    structure_types: Annotated[list[NonEmptyStr], Field(min_length=1)]
    temperature_range_K: NumericRange
    pressure_range_GPa: NumericRange
    supported_properties: Annotated[list[NonEmptyStr], Field(min_length=1)]
    forbidden_regions: list[NonEmptyStr]
    known_limitations: list[NonEmptyStr]
    source: ModelSource
    citation: NonEmptyStr
    license: NonEmptyStr
    distribution_policy: DistributionPolicy

    @field_validator("file_ref")
    @classmethod
    def require_logical_file_reference(cls, value: str) -> str:
        path = Path(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("file_ref must be a project-relative logical reference")
        return value

    @field_validator("type_map")
    @classmethod
    def require_unique_nonnegative_type_indices(cls, value: dict[str, int]) -> dict[str, int]:
        indices = list(value.values())
        if any(index < 0 for index in indices):
            raise ValueError("type indices must be non-negative")
        if len(set(indices)) != len(indices):
            raise ValueError("type indices must be unique")
        return value
