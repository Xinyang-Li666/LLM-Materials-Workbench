"""Assembly helpers for the OpenAI-compatible model runtime."""

from __future__ import annotations

import httpx

from ..routing import ModelProfile, ModelRouter, ModelTier, OutputValidator, RoleConfig
from .config import OpenAICompatibleSettings
from .openai_compatible import OpenAICompatibleClient
from .pricing import PricingCatalog


def build_model_router(
    settings: OpenAICompatibleSettings,
    validator: OutputValidator,
    pricing: PricingCatalog | None = None,
    *,
    role: str = "planning",
    transport: httpx.BaseTransport | None = None,
) -> ModelRouter:
    """Build one logical-role router over a shared compatible model endpoint."""

    strong_ids = {settings.strong_model, settings.reviewer_model}
    configured_ids = {
        settings.low_cost_model,
        settings.strong_model,
        settings.reviewer_model,
    }
    profiles = tuple(
        ModelProfile(
            model_id=model_id,
            tier=ModelTier.STRONG if model_id in strong_ids else ModelTier.LOW_COST,
            available=True,
        )
        for model_id in sorted(configured_ids)
    )
    client = OpenAICompatibleClient(
        settings,
        transport=transport,
        pricing=pricing,
    )
    return ModelRouter(
        profiles,
        RoleConfig(
            role=role,
            low_cost_model=settings.low_cost_model,
            strong_model=settings.strong_model,
            reviewer_model=settings.reviewer_model,
        ),
        client,
        validator,
    )
