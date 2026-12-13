"""
Custom exceptions for the YOLO inference service.

Provides domain-specific exceptions for better error handling.
"""

from collections.abc import Mapping
from typing import Any


class InferenceError(Exception):
    """Base exception for inference-related errors."""

    def __init__(self, message: str, model_name: str | None = None):
        self.message = message
        self.model_name = model_name
        super().__init__(self.message)


class ModelNotFoundError(InferenceError):
    """Raised when requested model is not available."""

    def __init__(self, model_name: str, available_models: list):
        self.available_models = available_models
        message = f"Model '{model_name}' not found. Available: {available_models}"
        super().__init__(message, model_name)


class InvalidImageError(InferenceError):
    """Raised when image validation fails."""

    def __init__(self, filename: str, reason: str):
        self.filename = filename
        self.reason = reason
        message = f"Invalid image '{filename}': {reason}"
        super().__init__(message)


class ClientConnectionError(InferenceError):
    """Raised when client connection fails."""

    def __init__(self, service: str, url: str, reason: str):
        self.service = service
        self.url = url
        self.reason = reason
        message = f'Failed to connect to {service} at {url}: {reason}'
        super().__init__(message)


class RequestRejectedError(Exception):
    """A service refused the request. The app answers ``status_code`` with
    ``{"detail": detail}``, the body an ``HTTPException`` carries, so services
    stay free of HTTP types. ``headers`` are sent with the answer (``Retry-After``)."""

    def __init__(self, status_code: int, detail: Any, headers: Mapping[str, str] | None = None):
        self.status_code = status_code
        self.detail = detail
        self.headers = headers
        super().__init__(f'{status_code}: {detail}')


class EngineUnavailableError(Exception):
    """The frame engine cannot take the photos of this request now (not ready, down, or still
    overloaded after its retries) and nothing of the request was stored: resending is safe. The
    app answers 503 with ``Retry-After`` (``engine_unavailable_response``).

    ``stage_timeout`` is set when the request's budget for the engine ended it
    (``stage=engine cause=slab attempts=7 waited_s=30.1``); the answer's detail then names it."""

    def __init__(self, message: str = '', *, stage_timeout: str | None = None) -> None:
        super().__init__(message)
        self.stage_timeout = stage_timeout
