"""Environment-only configuration for OpenAI-compatible model services."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import Field, SecretStr

from ..models import NonEmptyStr, StrictContract
from .errors import LLMConfigurationError


class ProviderCapabilities(StrictContract):
    supports_developer_role: bool = True
    supports_json_object: bool = True
    supports_json_schema: bool = False
    reports_cached_tokens: bool = False


class OpenAICompatibleSettings(StrictContract):
    base_url: NonEmptyStr
    api_key: SecretStr
    low_cost_model: NonEmptyStr
    strong_model: NonEmptyStr
    reviewer_model: NonEmptyStr
    timeout_seconds: float = Field(gt=0)
    max_retries: int = Field(ge=0, le=5)
    capabilities: ProviderCapabilities
    pricing_file: Path | None = None

    @classmethod
    def from_env(
        cls, environ: Mapping[str, str] | None = None
    ) -> OpenAICompatibleSettings:
        source = os.environ if environ is None else environ

        def required(name: str) -> str:
            value = source.get(name, "").strip()
            if not value:
                raise LLMConfigurationError(f"missing required environment value: {name}")
            return value

        base_url = required("LLM_MC_LLM_BASE_URL")
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise LLMConfigurationError("LLM base URL must use http or https")

        raw_timeout = source.get("LLM_MC_LLM_TIMEOUT_SECONDS", "120")
        try:
            timeout_seconds = float(raw_timeout)
        except ValueError as exc:
            raise LLMConfigurationError("LLM timeout must be a positive number") from exc
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise LLMConfigurationError("LLM timeout must be a positive number")

        raw_retries = source.get("LLM_MC_LLM_MAX_RETRIES", "2")
        try:
            max_retries = int(raw_retries)
        except ValueError as exc:
            raise LLMConfigurationError("LLM retries must be an integer from 0 to 5") from exc
        if max_retries < 0 or max_retries > 5:
            raise LLMConfigurationError("LLM retries must be an integer from 0 to 5")

        supports_json_schema = _parse_bool(
            source.get("LLM_MC_LLM_SUPPORTS_JSON_SCHEMA", "false"),
            name="LLM_MC_LLM_SUPPORTS_JSON_SCHEMA",
        )
        pricing_value = source.get("LLM_MC_LLM_PRICING_FILE", "").strip()
        return cls(
            base_url=base_url.rstrip("/"),
            api_key=SecretStr(required("LLM_MC_LLM_API_KEY")),
            low_cost_model=required("LLM_MC_LLM_LOW_COST_MODEL"),
            strong_model=required("LLM_MC_LLM_STRONG_MODEL"),
            reviewer_model=required("LLM_MC_LLM_REVIEWER_MODEL"),
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            capabilities=ProviderCapabilities(
                supports_json_schema=supports_json_schema,
            ),
            pricing_file=Path(pricing_value) if pricing_value else None,
        )


def _parse_bool(value: str, *, name: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise LLMConfigurationError(f"{name} must be true or false")
