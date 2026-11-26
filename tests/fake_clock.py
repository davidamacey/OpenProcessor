"""A clock a test moves by hand, for the code that budgets its waits (``src/clients/frame_engine``).

tenacity reads ``time.monotonic`` through its own ``time`` name, and the engine client through
its own, so :meth:`FakeClock.install` replaces both names with this clock; nothing else sees it.
A test advances it by awaiting :meth:`sleep` (the client's ``RETRY_SLEEP``) or by calling
:meth:`advance` from a fake engine, so a 120 s budget runs in microseconds.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import tenacity

from src.clients import frame_engine


if TYPE_CHECKING:
    import pytest


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    async def sleep(self, seconds: float) -> None:
        self.advance(seconds)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        face = SimpleNamespace(monotonic=self.monotonic)
        monkeypatch.setattr(tenacity, 'time', face)
        monkeypatch.setattr(frame_engine, 'time', face)
        monkeypatch.setattr(frame_engine, 'RETRY_SLEEP', self.sleep)
