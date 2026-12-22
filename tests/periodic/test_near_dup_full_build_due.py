"""``op.periodic.near_dup_full_build``: a library whose image level was not built this ISO week is asked for again
each day, so a failed or cancelled build does not wait for the next week (offline: recorders)."""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.services.periodic import near_dup_ticks as ticks


PROJECT = SimpleNamespace(id=uuid.UUID(int=3), slug='p3')
MONDAY = dt.date(2026, 11, 9)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {'built': dt.datetime(2026, 11, 3, tzinfo=dt.UTC), 'keys': []}

    async def run_started(_project: Any) -> dt.datetime | None:
        return state['built']

    async def has_profile(_project: Any) -> bool:
        return True

    async def start(_project: uuid.UUID, _kind: str, key: str, **_kw: Any) -> bool:
        state['keys'].append(key)
        return True

    async def each(_lock: int, body: Any, *, task: str) -> Any:
        await body(PROJECT)
        return SimpleNamespace()

    monkeypatch.setattr(ticks, '_image_run_started', run_started)
    monkeypatch.setattr(ticks, '_has_profile', has_profile)
    monkeypatch.setattr(ticks, 'start_job_or_busy', start)
    monkeypatch.setattr(ticks, 'for_each_project', each)
    return state


@pytest.mark.asyncio
async def test_a_week_without_a_build_is_asked_for_once_a_day(world: dict[str, Any]) -> None:
    for day in (0, 0, 1):
        await ticks.full_build_tick(today=MONDAY + dt.timedelta(days=day))

    first, again, next_day = world['keys']
    assert first == again != next_day


@pytest.mark.asyncio
async def test_a_build_of_this_week_ends_the_asking(world: dict[str, Any]) -> None:
    world['built'] = dt.datetime(2026, 11, 9, 0, 30, tzinfo=dt.UTC)

    await ticks.full_build_tick(today=MONDAY + dt.timedelta(days=2))

    assert world['keys'] == []


@pytest.mark.asyncio
async def test_a_level_never_built_is_left_to_its_first_build(world: dict[str, Any]) -> None:
    world['built'] = None

    await ticks.full_build_tick(today=MONDAY)

    assert world['keys'] == []
