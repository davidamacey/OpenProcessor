"""The built-in library's image level is started by the tick, since nobody starts it by hand."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.services.periodic import near_dup_ticks


NOW = 1_800_000_000.0
PROJECT: Any = SimpleNamespace(id=uuid.UUID(int=1))


def _run(age_s: float) -> Any:
    return SimpleNamespace(started_at=dt.datetime.fromtimestamp(NOW - age_s, dt.UTC))


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {'run': None, 'photos': False}

    class Session:
        async def __aenter__(self) -> Session:
            return self

        async def __aexit__(self, *_a: object) -> None:
            return None

    @asynccontextmanager
    async def tx(_session: object, _project: object) -> Any:
        yield

    async def current(*_a: object) -> Any:
        return state['run']

    async def added(_s: object, _p: object, seconds: int) -> bool:
        state['seconds'] = seconds
        return state['photos']

    monkeypatch.setattr(near_dup_ticks, 'async_session_factory', lambda: Session)
    monkeypatch.setattr(near_dup_ticks, 'project_tx', tx)
    monkeypatch.setattr(near_dup_ticks.repo, 'current_run', current)
    monkeypatch.setattr(near_dup_ticks, 'photo_added_since', added)
    return state


def due() -> bool:
    return asyncio.run(near_dup_ticks._core_image_due(PROJECT, NOW))


def test_a_library_with_no_image_run_is_due(stub: dict[str, Any]) -> None:
    assert due() is True


def test_a_young_run_is_never_rebuilt(stub: dict[str, Any]) -> None:
    stub.update(run=_run(near_dup_ticks.CORE_BUILD_GAP_S - 1), photos=True)
    assert due() is False


def test_an_old_run_is_rebuilt_only_when_photos_arrived_since_it_began(
    stub: dict[str, Any],
) -> None:
    stub.update(run=_run(3600), photos=False)
    assert due() is False
    stub.update(photos=True)
    assert due() is True
    assert stub['seconds'] == 3600
