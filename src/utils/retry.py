"""
Retry utilities for guaranteed request processing.

Implements exponential backoff with jitter for resilient inference.
Used to ensure requests are processed even under high load.
"""

import logging
import random
import re
from collections.abc import Callable
from typing import Any, TypeVar

import grpc
from tritonclient.utils import InferenceServerException

from src.config.engine_client import report_refused_sign_in


logger = logging.getLogger(__name__)

T = TypeVar('T')

# ``InferenceServerException.status()`` carries ``str(grpc.StatusCode)`` for a gRPC failure
# (tritonclient ``get_error_grpc``). DEADLINE_EXCEEDED is not retried: the caller's deadline
# already passed, and INVALID_ARGUMENT never succeeds on a second try.
RETRYABLE_STATUSES = frozenset(
    str(code)
    for code in (
        grpc.StatusCode.UNAVAILABLE,
        grpc.StatusCode.RESOURCE_EXHAUSTED,
        grpc.StatusCode.ABORTED,
    )
)


#: The statuses with which the engine refuses who is calling, not what is asked: a missing or wrong
#: secret (UNAUTHENTICATED), or a class, a folder or a method this client may not use
#: (PERMISSION_DENIED). A repeat gives the same answer and it says nothing of a photo or a model.
SIGN_IN_REFUSALS = frozenset(
    str(code) for code in (grpc.StatusCode.UNAUTHENTICATED, grpc.StatusCode.PERMISSION_DENIED)
)

#: The frame engine's refusal of a call on a model it does not hold (``front/tensor.rs``).
_NOT_READY_REFUSAL = re.compile(r"model '[^']*' is not ready")


class RetryExhaustedError(Exception):
    """Raised when all retry attempts are exhausted."""

    def __init__(self, message: str, last_error: Exception | None = None):
        super().__init__(message)
        self.last_error = last_error


class FrameEngineDeadlineError(RetryExhaustedError):
    """A model call missed its ``client_timeout``. Never retried; the API answers 504.

    A ``RetryExhaustedError`` so the route handlers that already re-raise it pass it through.
    """


#: What a model call raises: a server or gRPC failure (``InferenceServerException``), an
#: exhausted retry or missed deadline (``RetryExhaustedError``, ``FrameEngineDeadlineError``), a
#: socket error and an asyncio/stdlib timeout. Anything else is a bug in the caller.
MODEL_CALL_ERRORS: tuple[type[Exception], ...] = (
    InferenceServerException,
    RetryExhaustedError,
    OSError,
    TimeoutError,
)


def note_refused_sign_in(error: BaseException) -> bool:
    """Whether the engine refused this client's sign-in (:data:`SIGN_IN_REFUSALS`), which is then
    logged once. Such a call is never made again. ``error`` is a ``tritonclient`` failure or one of
    ours that carries its ``status`` text."""
    if isinstance(error, InferenceServerException):
        status = error.status()
    else:
        status = getattr(error, 'status', None)
    if not isinstance(status, str) or status not in SIGN_IN_REFUSALS:
        return False
    report_refused_sign_in(status)
    return True


def refused_sign_in_in(error: BaseException) -> bool:
    """:func:`note_refused_sign_in` of ``error`` or of a failure it was raised from, followed as a traceback
    shows them: a caller that only says "the engine did not answer" keeps the refusal as its cause."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if note_refused_sign_in(current):
            return True
        seen.add(id(current))
        current = current.__cause__ or (
            None if current.__suppress_context__ else current.__context__
        )
    return False


def is_not_ready_refusal(error: BaseException) -> bool:
    """Whether the engine refused the call because it does not hold the model: ``UNAVAILABLE`` "model
    'x' is not ready". Loading the model answers it; waiting does not."""
    return (
        isinstance(error, InferenceServerException)
        and error.status() == str(grpc.StatusCode.UNAVAILABLE)
        and _NOT_READY_REFUSAL.fullmatch(error.message()) is not None
    )


def is_retryable_error(error: BaseException) -> bool:
    """Whether a model client error is transient: its ``status()`` is in ``RETRYABLE_STATUSES``, and it
    is not the refusal of a model the engine does not hold (:func:`is_not_ready_refusal`)."""
    return (
        isinstance(error, InferenceServerException)
        and error.status() in RETRYABLE_STATUSES
        and not is_not_ready_refusal(error)
    )


def retry_sync[T](
    func: Callable[..., T],
    *args: Any,
    max_retries: int = 3,
    base_delay: float = 0.1,
    max_delay: float = 5.0,
    exponential_base: float = 2.0,
    jitter: float = 0.1,
    **kwargs: Any,
) -> T:
    """
    Retry a sync function with exponential backoff and jitter.

    Same as retry_async but for synchronous functions.
    """
    import time

    last_error = None

    for attempt in range(max_retries + 1):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            last_error = e

            if not is_retryable_error(e):
                raise

            if attempt == max_retries:
                break

            delay = min(base_delay * (exponential_base**attempt), max_delay)
            # Note: random.random() is acceptable here for non-cryptographic jitter
            jitter_amount = delay * jitter * random.random()
            delay += jitter_amount

            logger.warning(f'Retry {attempt + 1}/{max_retries} after {delay:.2f}s: {e}')

            time.sleep(delay)

    raise RetryExhaustedError(
        f'All {max_retries} retries exhausted',
        last_error=last_error,
    )
