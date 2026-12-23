"""
Custom exceptions for the YOLO inference service.

Provides domain-specific exceptions for better error handling.
"""

from collections.abc import Mapping
from dataclasses import dataclass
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


@dataclass(frozen=True)
class ModelLoadFailure:
    """A model the engine was asked to load for a request and did not: waiting alone does not bring it."""

    model: str
    reason: str
    """The engine's own words."""
    card_full: bool
    """The card had no room: it can load once something else leaves the card."""
    needed_mib: int | None = None
    free_mib: int | None = None

    def sentence(self) -> str:
        if not self.card_full:
            return f'The model {self.model} could not be loaded: {self.reason}'
        figures = (
            ''
            if self.needed_mib is None or self.free_mib is None
            else f' It needs {self.needed_mib} MiB and {self.free_mib} MiB are free.'
        )
        return f'The GPU has no room for the model {self.model}.{figures}'


class EngineUnavailableError(Exception):
    """The frame engine cannot take the photos of this request now (not ready, down, or still
    overloaded after its retries) and nothing of the request was stored: resending is safe. The
    app answers 503 with ``Retry-After`` (``engine_unavailable_response``).

    ``stage_timeout`` is set when the request's budget for the engine ended it
    (``stage=engine cause=slab attempts=7 waited_s=30.1``); the answer's detail then names it.
    ``load_failure`` is set when a model the request needs failed to load, so a client can tell that
    from a model that is still loading."""

    def __init__(
        self,
        message: str = '',
        *,
        stage_timeout: str | None = None,
        load_failure: ModelLoadFailure | None = None,
    ) -> None:
        super().__init__(message)
        self.stage_timeout = stage_timeout
        self.load_failure = load_failure
