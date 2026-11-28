"""The nightly health tick: one ``library_health`` job per library per local day, from 02:00 on."""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.config import advisory_locks
from src.services.library.settings import LibraryValues, moment_of
from src.services.periodic import library_health as tick


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


class _Session:
    pass


def _project(record: Any, slug: str = 'memories') -> Any:
    return cast('Any', type('P', (), {'id': uuid.uuid4(), 'slug': slug, 'record': record}))


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []

    async def start(_project_id: Any, kind: str, key: str, **_: Any) -> bool:
        calls.append((kind, key))
        return True

    @asynccontextmanager
    async def session() -> AsyncIterator[_Session]:
        yield _Session()

    async def moment(_session: Any, _project: Any, now: dt.datetime) -> Any:
        return moment_of(LibraryValues(), now)

    monkeypatch.setattr(tick, 'start_job_or_busy', start)
    monkeypatch.setattr(tick, 'async_session_factory', lambda: session)
    monkeypatch.setattr(tick.library_settings, 'local_moment', moment)
    return calls


@pytest.mark.asyncio
async def test_the_check_starts_from_the_second_local_hour_once_a_day(
    started: list[tuple[str, str]], library_record: Any
) -> None:
    project = _project(library_record)
    utc = dt.UTC

    assert not await tick.start_one(project, dt.datetime(2026, 11, 28, 1, 59, tzinfo=utc))
    assert started == [], 'before 02:00 nothing starts'
    assert await tick.start_one(project, dt.datetime(2026, 11, 28, 2, 5, tzinfo=utc))
    assert await tick.start_one(project, dt.datetime(2026, 11, 28, 9, 5, tzinfo=utc))
    assert started == [
        ('library_health', 'library_health:memories:2026-11-28'),
        ('library_health', 'library_health:memories:2026-11-28'),
    ], 'the same key all day, so the job service starts one'
    assert await tick.start_one(project, dt.datetime(2026, 11, 29, 3, 0, tzinfo=utc))
    assert started[-1] == ('library_health', 'library_health:memories:2026-11-29')


@pytest.mark.asyncio
async def test_a_workspace_project_gets_no_health_check(
    started: list[tuple[str, str]], workspace_record: Any
) -> None:
    assert not await tick.start_one(
        _project(workspace_record, 'cats'), dt.datetime(2026, 11, 28, 3, 0, tzinfo=dt.UTC)
    )
    assert started == []


def test_the_tick_body_has_its_own_lock_class() -> None:
    assert advisory_locks.LIBRARY_HEALTH_NIGHTLY == 90
