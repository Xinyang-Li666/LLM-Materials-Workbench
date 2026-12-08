"""Concrete LLM client implementations."""

from .config import OpenAICompatibleSettings, ProviderCapabilities
from .errors import (
    LLMAuthenticationError,
    LLMClientError,
    LLMConfigurationError,
    LLMRateLimitError,
    LLMRequestError,
    LLMResponseFormatError,
    LLMServerError,
    LLMTimeoutError,
    LLMTransportError,
)
from .factory import build_model_router
from .openai_compatible import OpenAICompatibleClient
from .pricing import PricingCatalog, PricingEntry
from .provenance import (
    ModelProvenanceWriter,
    ProvenanceConflictError,
    summarize_model_sources,
)

__all__ = [
    "LLMAuthenticationError",
    "LLMClientError",
    "LLMConfigurationError",
    "LLMRateLimitError",
    "LLMRequestError",
    "LLMResponseFormatError",
    "LLMServerError",
    "LLMTimeoutError",
    "LLMTransportError",
    "OpenAICompatibleClient",
    "OpenAICompatibleSettings",
    "ModelProvenanceWriter",
    "PricingCatalog",
    "PricingEntry",
    "ProviderCapabilities",
    "ProvenanceConflictError",
    "summarize_model_sources",
    "build_model_router",
]
