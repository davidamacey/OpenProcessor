"""A library job step waits out a restart of the frame-engine front instead of failing (chapter 11 gate)."""

from __future__ import annotations

import pytest
from tenacity import wait_none

from src.clients.photo_path_errors import PhotoPathRefusedError, PhotoPathUnavailableError
from src.services.jobs import front_outage


@pytest.fixture(autouse=True)
def _no_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(front_outage, 'FRONT_OUTAGE_WAIT', wait_none())


@pytest.mark.asyncio
async def test_a_front_that_does_not_resolve_is_retried_until_it_answers() -> None:
    calls = {'n': 0}

    async def step() -> str:
        calls['n'] += 1
        if calls['n'] <= 3:
            raise PhotoPathUnavailableError('photo-path list: ConnectError name not resolvable')
        return 'done'

    assert await front_outage.through_front_outage(step) == 'done'
    assert calls['n'] == 4


@pytest.mark.asyncio
async def test_the_wait_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(front_outage, 'FRONT_OUTAGE_BUDGET_S', 0.0)

    async def step() -> None:
        raise PhotoPathUnavailableError('down')

    with pytest.raises(PhotoPathUnavailableError):
        await front_outage.through_front_outage(step)


@pytest.mark.asyncio
async def test_a_refusal_is_not_retried() -> None:
    calls = {'n': 0}

    async def step() -> None:
        calls['n'] += 1
        raise PhotoPathRefusedError('list', 'store_not_local', 'no')

    with pytest.raises(PhotoPathRefusedError):
        await front_outage.through_front_outage(step)
    assert calls['n'] == 1
