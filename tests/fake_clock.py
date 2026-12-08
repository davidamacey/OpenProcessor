"""A clock a test moves by hand, for the code that budgets its waits (``src/clients/frame_engine``).

tenacity reads ``time.monotonic`` through its own ``time`` name, and the engine client through
its own, so :meth:`ManualClock.install` replaces both names with this clock; nothing else sees it.
A test advances it by awaiting `async_sleep` (the client's ``RETRY_SLEEP``) or by calling
:meth:`advance` from a fake engine, so a 120 s budget runs in microseconds.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import tenacity

from src.clients import frame_engine
from src.db.schema_check import Clock


if TYPE_CHECKING:
    import pytest


class ManualClock:
    """Time that only moves when a test (or something that sleeps) moves it.

    ``sleep`` is the blocking ``time.sleep`` stand-in and ``async_sleep`` the awaitable one; both
    advance the clock and are recorded in ``slept``, so a bounded wait ends at once. The instance is
    callable (a ``monotonic`` function), and :meth:`clock` hands it to code that takes a
    :class:`~src.db.schema_check.Clock`.
    """

    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.advance(seconds)

    async def async_sleep(self, seconds: float) -> None:
        self.sleep(seconds)

    def clock(self) -> Clock:
        return Clock(sleep=self.sleep, monotonic=self.monotonic)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        face = SimpleNamespace(monotonic=self.monotonic)
        monkeypatch.setattr(tenacity, 'time', face)
        monkeypatch.setattr(frame_engine, 'time', face)
        monkeypatch.setattr(frame_engine, 'RETRY_SLEEP', self.async_sleep)
