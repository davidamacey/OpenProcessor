"""
Custom exceptions for the YOLO inference service.

Provides domain-specific exceptions for better error handling.
"""

from collections.abc import Mapping
from typing import Any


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
