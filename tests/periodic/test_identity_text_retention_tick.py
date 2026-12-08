"""``op.periodic.identity_text_retention``: a project with a "keep for N days" setting and a reading run older than it
gets the purge job with that bound; a project with no setting, or no old run, gets nothing (offline: the policy, the
probe and the start are recorders)."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.services.periodic import identity_text_retention as tick


def project(n: int, kind: str = 'library') -> Any:
    return SimpleNamespace(
        id=uuid.UUID(int=n), slug=f'p{n}', record=SimpleNamespace(kind=kind), lock_key=n
    )


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'projects': [],
        'days': {},
        'old': set(),
        'unmarked': set(),
        'busy': set(),
        'started': [],
    }

    @asynccontextmanager
    async def session():
        yield object()

    @asynccontextmanager
    async def scope(_session: Any, _project: uuid.UUID):
        yield

    async def policy(_session: Any, project_id: uuid.UUID) -> Any:
        if project_id not in state['days']:
            return None
        return SimpleNamespace(raw_retention_days=state['days'][project_id])

    async def has_old(_session: Any, project_id: uuid.UUID, days: int) -> bool:
        assert days == state['days'][project_id]
        return project_id in state['old']

    async def scope_of(_session: Any, project_id: uuid.UUID) -> tuple[str, ...]:
        if project_id in state['unmarked']:
            raise tick.IdentityTextNotMarkedError
        return ()

    async def start(project_id: uuid.UUID, kind: str, key: str, **kw: Any) -> bool:
        if project_id in state['busy']:
            return False
        state['started'].append((project_id, kind, key, kw['params']))
        return True

    async def each(lock_class: int, body: Any, *, task: str) -> Any:
        assert (lock_class, task) == (tick.IDENTITY_TEXT_RETENTION, tick.TASK)
        for one in state['projects']:
            await body(one)
        return SimpleNamespace()

    monkeypatch.setattr(tick, 'async_session_factory', lambda: session)
    monkeypatch.setattr(tick, 'project_tx', scope)
    monkeypatch.setattr(tick.policies, 'read_policy', policy)
    monkeypatch.setattr(tick.rows, 'has_run_before', has_old)
    monkeypatch.setattr(tick, 'purge_scope', scope_of)
    monkeypatch.setattr(tick, 'start_job_or_busy', start)
    monkeypatch.setattr(tick, 'for_each_project', each)
    return state


def keep(world: dict[str, Any], one: Any, days: int | None, *, old: bool = True) -> None:
    world['projects'].append(one)
    if days is not None:
        world['days'][one.id] = days
    if old:
        world['old'].add(one.id)


@pytest.mark.asyncio
async def test_a_project_with_a_retention_and_an_old_run_gets_the_bounded_purge(
    world: dict[str, Any],
) -> None:
    one = project(1)
    keep(world, one, 30)

    await tick.tick(now=86400.0 * 5 + 10)

    assert world['started'] == [
        (
            one.id,
            'identity_text_purge',
            'identity_text_purge:p1:retention:5',
            {'retention_days': 30},
        )
    ]


@pytest.mark.asyncio
async def test_no_retention_setting_means_no_purge(world: dict[str, Any]) -> None:
    keep(world, project(1), None)

    await tick.tick(now=0.0)

    assert world['started'] == []


@pytest.mark.asyncio
async def test_a_retention_with_no_run_older_than_it_starts_nothing(world: dict[str, Any]) -> None:
    keep(world, project(1), 30, old=False)

    await tick.tick(now=0.0)

    assert world['started'] == []


@pytest.mark.asyncio
async def test_a_workspace_that_marks_no_identity_text_is_skipped(world: dict[str, Any]) -> None:
    one = project(1, kind='workspace')
    keep(world, one, 30)
    world['unmarked'].add(one.id)

    await tick.tick(now=0.0)

    assert world['started'] == []


@pytest.mark.asyncio
async def test_at_most_four_start_per_tick(world: dict[str, Any]) -> None:
    for n in range(1, 8):
        keep(world, project(n), 30)

    await tick.tick(now=0.0)

    assert len(world['started']) == tick.MAX_STARTS_PER_TICK
