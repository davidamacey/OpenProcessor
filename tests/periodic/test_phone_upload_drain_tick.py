"""``op.periodic.phone_upload_drain``: a library with a due or an unfinished upload and no live drain gets the drain
job, a busy start is nothing, a workspace is never started, and the refusals of no device are deleted after their
days (offline: the reads, the deletes and the start are recorders)."""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.services.periodic import phone_upload_drain as tick


NOW = 1_800_000_000.0


def project(n: int, kind: str = 'library') -> Any:
    return SimpleNamespace(
        id=uuid.UUID(int=n), slug=f'p{n}', record=SimpleNamespace(kind=kind), lock_key=n
    )


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'projects': [],
        'open': set(),
        'busy': set(),
        'started': [],
        'deleted': [],
        'asked': [],
        'retried': [],
        'given_up': set(),
    }

    @asynccontextmanager
    async def session():
        yield object()

    @asynccontextmanager
    async def scope(_session: Any, _project: uuid.UUID):
        yield

    async def has_open(_session: Any, project_id: uuid.UUID) -> bool:
        state['asked'].append(project_id)
        return project_id in state['open']

    async def delete_failed_orphans(
        _session: Any, project_id: uuid.UUID, before: dt.datetime
    ) -> int:
        state['deleted'].append((project_id, before))
        return 0

    async def retry_given_up(_session: Any, project_id: uuid.UUID, before: dt.datetime) -> int:
        state['retried'].append((project_id, before))
        if project_id not in state['given_up']:
            return 0
        state['open'].add(project_id)
        return 1

    async def start(project_id: uuid.UUID, kind: str, key: str, **_kw: Any) -> bool:
        if project_id in state['busy']:
            return False
        state['started'].append((project_id, kind, key))
        return True

    async def each(lock_class: int, body: Any, *, task: str) -> Any:
        assert (lock_class, task) == (tick.PHONE_UPLOAD_DRAIN, tick.TASK)
        for one in state['projects']:
            await body(one)
        return SimpleNamespace()

    monkeypatch.setattr(tick, 'async_session_factory', lambda: session)
    monkeypatch.setattr(tick, 'project_tx', scope)
    monkeypatch.setattr(tick.uploads, 'has_open', has_open)
    monkeypatch.setattr(tick.uploads, 'delete_failed_orphans', delete_failed_orphans)
    monkeypatch.setattr(tick.uploads, 'retry_given_up', retry_given_up)
    monkeypatch.setattr(tick, 'start_job_or_busy', start)
    monkeypatch.setattr(tick, 'for_each_project', each)
    return state


@pytest.mark.asyncio
async def test_a_library_with_rows_to_do_and_no_drain_gets_one_and_a_quiet_library_gets_none(
    world: dict[str, Any],
) -> None:
    waiting, quiet = project(1), project(2)
    world['projects'] += [waiting, quiet]
    world['open'].add(waiting.id)
    await tick.tick(now=NOW)
    assert world['started'] == [
        (waiting.id, 'phone_upload_process', f'phone_upload_process:tick:p1:{int(NOW // 60)}')
    ]


@pytest.mark.asyncio
async def test_a_start_that_meets_a_live_drain_is_nothing(world: dict[str, Any]) -> None:
    busy = project(1)
    world['projects'].append(busy)
    world['open'].add(busy.id)
    world['busy'].add(busy.id)
    await tick.tick(now=NOW)
    assert world['started'] == []


@pytest.mark.asyncio
async def test_the_key_carries_the_minute_so_the_next_tick_starts_a_new_drain_and_a_repeat_starts_none(
    world: dict[str, Any],
) -> None:
    one = project(1)
    world['projects'].append(one)
    world['open'].add(one.id)
    await tick.tick(now=NOW)
    await tick.tick(now=NOW + 60)
    keys = [key for _, _, key in world['started']]
    assert len(set(keys)) == 2
    assert keys[1].endswith(str(int(NOW // 60) + 1))


@pytest.mark.asyncio
async def test_a_workspace_is_never_asked_or_started(world: dict[str, Any]) -> None:
    workspace = project(1, kind='workspace')
    world['projects'].append(workspace)
    world['open'].add(workspace.id)
    await tick.tick(now=NOW)
    assert world['asked'] == []
    assert world['started'] == []
    assert world['deleted'] == []


@pytest.mark.asyncio
async def test_the_refusals_of_no_device_older_than_thirty_days_are_deleted_in_every_library(
    world: dict[str, Any],
) -> None:
    one, two = project(1), project(2)
    world['projects'] += [one, two]
    await tick.tick(now=NOW)
    cutoff = dt.datetime.fromtimestamp(NOW, dt.UTC) - dt.timedelta(days=30)
    assert world['deleted'] == [(one.id, cutoff), (two.id, cutoff)]


@pytest.mark.asyncio
async def test_a_photo_the_server_gave_up_on_is_tried_again_after_a_day_with_no_phone_asking(
    world: dict[str, Any],
) -> None:
    one = project(1)
    world['projects'].append(one)
    world['given_up'].add(one.id)
    await tick.tick(now=NOW)
    day = dt.datetime.fromtimestamp(NOW, dt.UTC) - dt.timedelta(days=1)
    assert world['retried'] == [(one.id, day)]
    assert [project_id for project_id, _, _ in world['started']] == [one.id], (
        'the same tick starts the drain'
    )
