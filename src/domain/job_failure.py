"""A job handler's way to end ``failed`` with a stable code the client can act on."""

from __future__ import annotations

from src.config.engine_client import REFUSED_CODE, REFUSED_MESSAGE


class JobFailedError(RuntimeError):
    """Raised by a handler to fail its job. ``code`` is served as the job's ``error_code`` and
    the message as its ``error_message`` (any other exception is ``handler_error``)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class EngineCredentialsRefusedError(JobFailedError):
    """An engine refused this server's sign-in. Nothing is waited for and nothing is judged: the job's photos and
    videos stay as they were, to be run again once the secret is right."""

    def __init__(self, message: str = REFUSED_MESSAGE) -> None:
        super().__init__(REFUSED_CODE, message)
