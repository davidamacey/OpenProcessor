"""``op.periodic.identity_text_purge``: a library whose effective mode is ``off`` and that still holds a reading gets
the purge job, and nothing else does (offline: the reads, the mode and the start are recorders)."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.services.periodic import identity_text_purge as tick


def project(n: int, kind: str = 'library') -> Any:
    return SimpleNamespace(
        id=uuid.UUID(int=n), slug=f'p{n}', record=SimpleNamespace(kind=kind), lock_key=n
    )


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'projects': [],
        'modes': {},
        'left': {},
        'busy': set(),
        'started': [],
        'asked': [],
    }

    @asynccontextmanager
    async def session():
        yield object()

    @asynccontextmanager
    async def scope(_session: Any, _project: uuid.UUID):
        yield

    async def mode(_session: Any, project_id: uuid.UUID) -> str:
        return state['modes'].get(project_id, 'raw')

    async def left(_session: Any, project_id: uuid.UUID) -> dict[str, int]:
        state['asked'].append(project_id)
        return {'box_texts': 0, 'crop_lines': 0, 'txt': 0, **state['left'].get(project_id, {})}

    async def start(project_id: uuid.UUID, kind: str, key: str, **_kw: Any) -> bool:
        if project_id in state['busy']:
            return False
        state['started'].append((project_id, kind, key))
        return True

    async def each(lock_class: int, body: Any, *, task: str) -> Any:
        assert (lock_class, task) == (tick.IDENTITY_TEXT_PURGE_SWEEP, tick.TASK)
        for one in state['projects']:
            await body(one)
        return SimpleNamespace()

    monkeypatch.setattr(tick, 'async_session_factory', lambda: session)
    monkeypatch.setattr(tick, 'project_tx', scope)
    monkeypatch.setattr(tick, 'project_mode', mode)
    monkeypatch.setattr(tick.rows, 'readings_left', left)
    monkeypatch.setattr(tick, 'start_job_or_busy', start)
    monkeypatch.setattr(tick, 'for_each_project', each)
    return state


def off_with_readings(world: dict[str, Any], one: Any) -> None:
    world['projects'].append(one)
    world['modes'][one.id] = 'off'
    world['left'][one.id] = {'txt': 3}


@pytest.mark.asyncio
async def test_a_library_that_is_off_and_holds_a_reading_gets_the_purge(
    world: dict[str, Any],
) -> None:
    one = project(1)
    off_with_readings(world, one)

    await tick.tick(now=7200.0 * 5)

    assert world['started'] == [(one.id, 'identity_text_purge', 'identity_text_purge:p1:10')]


@pytest.mark.asyncio
async def test_the_key_carries_the_hour_so_a_failed_purge_is_tried_again_later(
    world: dict[str, Any],
) -> None:
    off_with_readings(world, project(1))

    await tick.tick(now=3600.0 * 3 + 5)
    await tick.tick(now=3600.0 * 3 + 600)
    await tick.tick(now=3600.0 * 4)

    assert [k for _, _, k in world['started']] == [
        'identity_text_purge:p1:3',
        'identity_text_purge:p1:3',
        'identity_text_purge:p1:4',
    ]


@pytest.mark.asyncio
async def test_a_library_that_is_off_with_nothing_left_starts_nothing(
    world: dict[str, Any],
) -> None:
    one = project(1)
    world['projects'].append(one)
    world['modes'][one.id] = 'off'

    await tick.tick(now=0.0)

    assert world['asked'] == [one.id]
    assert world['started'] == []


@pytest.mark.asyncio
async def test_a_library_that_is_not_off_is_not_even_counted(world: dict[str, Any]) -> None:
    one = project(1)
    world['projects'].append(one)
    world['left'][one.id] = {'txt': 9}

    await tick.tick(now=0.0)

    assert world['asked'] == []
    assert world['started'] == []


@pytest.mark.asyncio
async def test_a_workspace_is_never_started_here(world: dict[str, Any]) -> None:
    off_with_readings(world, project(1, kind='workspace'))

    await tick.tick(now=0.0)

    assert world['asked'] == []
    assert world['started'] == []


@pytest.mark.asyncio
async def test_at_most_the_cap_is_started_per_tick_and_a_busy_library_does_not_count(
    world: dict[str, Any],
) -> None:
    ones = [project(n) for n in range(1, 9)]
    for one in ones:
        off_with_readings(world, one)
    world['busy'].add(ones[0].id)

    await tick.tick(now=0.0)

    assert [p for p, _, _ in world['started']] == [
        o.id for o in ones[1 : 1 + tick.MAX_STARTS_PER_TICK]
    ]
