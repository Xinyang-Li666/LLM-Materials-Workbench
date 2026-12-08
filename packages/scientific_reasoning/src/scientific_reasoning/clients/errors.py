"""Errors raised by concrete LLM clients."""

from __future__ import annotations


class LLMClientError(RuntimeError):
    """Base error with a stable code and retry classification."""

    def __init__(self, code: str, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable


class LLMConfigurationError(LLMClientError):
    def __init__(self, message: str) -> None:
        super().__init__("LLM_CONFIGURATION_ERROR", message, retryable=False)


class LLMAuthenticationError(LLMClientError):
    def __init__(self, message: str) -> None:
        super().__init__("LLM_AUTHENTICATION_ERROR", message, retryable=False)


class LLMRequestError(LLMClientError):
    def __init__(self, message: str) -> None:
        super().__init__("LLM_REQUEST_ERROR", message, retryable=False)


class LLMRateLimitError(LLMClientError):
    def __init__(self, message: str) -> None:
        super().__init__("LLM_RATE_LIMITED", message, retryable=True)


class LLMTimeoutError(LLMClientError):
    def __init__(self, message: str) -> None:
        super().__init__("LLM_TIMEOUT", message, retryable=True)


class LLMTransportError(LLMClientError):
    def __init__(self, message: str) -> None:
        super().__init__("LLM_TRANSPORT_ERROR", message, retryable=True)


class LLMServerError(LLMClientError):
    def __init__(self, message: str) -> None:
        super().__init__("LLM_SERVER_ERROR", message, retryable=True)


class LLMResponseFormatError(LLMClientError):
    def __init__(self, message: str) -> None:
        super().__init__("LLM_RESPONSE_FORMAT_ERROR", message, retryable=False)
