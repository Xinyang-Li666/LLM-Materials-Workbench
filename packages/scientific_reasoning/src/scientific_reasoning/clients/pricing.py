"""Optional, explicitly configured model pricing."""

from __future__ import annotations

import json
import math
from pathlib import Path

from pydantic import Field, field_validator, model_validator

from ..models import NonEmptyStr, StrictContract


class PricingEntry(StrictContract):
    model_id: NonEmptyStr
    input_usd_per_million: float = Field(ge=0)
    output_usd_per_million: float = Field(ge=0)
    cached_input_usd_per_million: float | None = Field(default=None, ge=0)

    @field_validator(
        "input_usd_per_million",
        "output_usd_per_million",
        "cached_input_usd_per_million",
    )
    @classmethod
    def require_finite_price(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("model prices must be finite")
        return value


class PricingCatalog(StrictContract):
    models: tuple[PricingEntry, ...] = ()

    @model_validator(mode="after")
    def require_unique_models(self) -> PricingCatalog:
        model_ids = [entry.model_id for entry in self.models]
        if len(model_ids) != len(set(model_ids)):
            raise ValueError("duplicate model_id in pricing catalog")
        return self

    @classmethod
    def from_json(cls, path: Path) -> PricingCatalog:
        if not path.is_file():
            return cls()
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls.model_validate(payload)

    def cost(
        self,
        model_id: str,
        input_tokens: int | None,
        output_tokens: int | None,
        cached_tokens: int | None,
    ) -> float | None:
        if input_tokens is None or output_tokens is None:
            return None
        if min(input_tokens, output_tokens, cached_tokens or 0) < 0:
            return None
        entry = next((item for item in self.models if item.model_id == model_id), None)
        if entry is None:
            return None

        cached = min(cached_tokens or 0, input_tokens)
        uncached = input_tokens - cached
        cached_rate = (
            entry.cached_input_usd_per_million
            if entry.cached_input_usd_per_million is not None
            else entry.input_usd_per_million
        )
        return (
            uncached * entry.input_usd_per_million
            + cached * cached_rate
            + output_tokens * entry.output_usd_per_million
        ) / 1_000_000
