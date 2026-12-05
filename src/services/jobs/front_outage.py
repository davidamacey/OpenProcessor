"""A job step that outlasts a restart of the frame-engine front.

The photo-path client retries a refused connection a few times (about two seconds), then raises
:class:`~src.clients.photo_path_errors.PhotoPathUnavailableError`; a name that does not resolve while the
stack is down or coming up ends there too. A job that runs through such a restart would fail for a fault that
heals in a minute, so the step is repeated with exponential backoff until a budget is spent, the way
``src.tasks.runtime.context`` waits for the database. Only :class:`PhotoPathUnavailableError` is repeated: a
refused call or a missing file is a real answer and passes through at once.
tenacity docs: https://tenacity.readthedocs.io/en/stable/ (``AsyncRetrying``, ``wait_exponential``,
``stop_after_delay``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_delay, wait_exponential

from src.clients.photo_path_errors import PhotoPathUnavailableError


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

FRONT_OUTAGE_WAIT = wait_exponential(multiplier=1, max=30)
FRONT_OUTAGE_BUDGET_S = 600.0


async def through_front_outage[T](step: Callable[[], Awaitable[T]]) -> T:
    """Run ``step`` (idempotent), repeating it while the front is unavailable, for at most the budget."""
    async for attempt in AsyncRetrying(
        retry=retry_if_exception_type(PhotoPathUnavailableError),
        wait=FRONT_OUTAGE_WAIT,
        stop=stop_after_delay(FRONT_OUTAGE_BUDGET_S),
        reraise=True,
    ):
        with attempt:
            return await step()
    raise AssertionError('unreachable')  # pragma: no cover - AsyncRetrying always yields
