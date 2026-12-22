from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import pytest

from src.db.repos import erasure_redrive
from src.services.erasure import files


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fixtures.job_fixtures import FakeProducer


@pytest.fixture(autouse=True)
def _no_real_broker(broker: FakeProducer) -> None:
    """A photo erase ends by starting ``library_render_sweep``; the recording fake takes that
    message so no test of this directory reaches a broker."""


@pytest.fixture
def nothing_held(monkeypatch: pytest.MonkeyPatch) -> None:
    """The check each file step makes just before it acts, answering that nothing is held again."""

    @contextlib.asynccontextmanager
    async def scope(*_args: object) -> AsyncIterator[object]:
        yield object()

    async def held_again(*_args: object, **_kwargs: object) -> set[tuple[str, str]]:
        return set()

    monkeypatch.setattr(files, 'async_session_factory', lambda: scope)
    monkeypatch.setattr(files, 'deployment_tx', scope)
    monkeypatch.setattr(erasure_redrive, 'held_again', held_again)
