"""Common validated values for public contracts."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
NonNegativeFloat = Annotated[float, Field(ge=0)]


class StrictContract(BaseModel):
    """Base class that rejects silent fields and accidental mutation."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class NumericRange(StrictContract):
    """Inclusive numeric range whose unit is carried by its parent field name."""

    minimum: float
    maximum: float

    @model_validator(mode="after")
    def validate_order(self) -> "NumericRange":
        if self.maximum < self.minimum:
            raise ValueError("maximum must be greater than or equal to minimum")
        return self


class FractionRange(NumericRange):
    """Inclusive composition fraction range."""

    minimum: Annotated[float, Field(ge=0, le=1)]
    maximum: Annotated[float, Field(ge=0, le=1)]

