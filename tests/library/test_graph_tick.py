"""The nightly graph tick without a database: after local hour 2 it starts one build a day for every library
project (the people screens read the graph even with memories off), never for a workspace, with a key that
carries the library's date so a later hourly tick or a message delivered twice starts nothing more."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.config.advisory_locks import LIBRARY_GRAPH_NIGHTLY, LIBRARY_STATISTICS_NIGHTLY
from src.services.library import settings
from src.services.periodic import library_graph, library_statistics, nightly
from src.services.periodic.runner import TickProject, TickReport
from tests._fake_args import fake_project_record


if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    import pytest

PROJECT = uuid.UUID(int=21)


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _tick(
    monkeypatch: pytest.MonkeyPatch,
    at: dt.datetime,
    time_zone: str | None = None,
    *,
    tick: Callable[[dt.datetime], Coroutine[Any, Any, TickReport]] = library_graph.tick,
    asked: tuple[int, str] = (LIBRARY_GRAPH_NIGHTLY, 'op.periodic.library_graph'),
) -> list[tuple[str, str]]:
    started: list[tuple[str, str]] = []

    def project(slug: str, kind: str) -> TickProject:
        return TickProject(
            uuid.uuid5(PROJECT, slug), slug, 1, fake_project_record(SimpleNamespace(kind=kind))
        )

    async def for_each(lock: int, body: Any, *, task: str) -> TickReport:
        assert (lock, task) == asked
        for p in (
            project('one', 'library'),
            project('two', 'library'),
            project('lab', 'workspace'),
        ):
            await body(p)
        return TickReport()

    async def moment(_session: Any, _project: uuid.UUID, now: dt.datetime) -> Any:
        values = settings.values_of({} if time_zone is None else {'time_zone': time_zone})
        return settings.moment_of(values, now)

    async def start(_project: Any, kind: str, key: str) -> bool:
        started.append((kind, key))
        return True

    monkeypatch.setattr(nightly, 'for_each_project', for_each)
    monkeypatch.setattr(nightly.library_settings, 'local_moment', moment)
    monkeypatch.setattr(nightly, 'start_job_or_busy', start)
    monkeypatch.setattr(nightly, 'async_session_factory', lambda: _Session)
    asyncio.run(tick(at))
    return started


def test_the_graph_is_built_after_the_meanings_and_before_the_memories() -> None:
    from src.services.periodic import library_meanings, library_memories

    assert library_meanings.HOUR < library_graph.HOUR < library_memories.HOUR


def test_each_library_gets_one_build_a_local_day_and_no_workspace_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = _tick(monkeypatch, dt.datetime(2026, 12, 4, 2, 10, tzinfo=dt.UTC))
    assert started == [
        ('library_graph_build', 'library_graph:one:2026-12-04'),
        ('library_graph_build', 'library_graph:two:2026-12-04'),
    ]


def test_a_later_tick_of_the_same_day_asks_for_the_same_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    early = _tick(monkeypatch, dt.datetime(2026, 12, 4, 2, 10, tzinfo=dt.UTC))
    late = _tick(monkeypatch, dt.datetime(2026, 12, 4, 19, 10, tzinfo=dt.UTC))
    assert early == late, 'the idempotency key is the day, so the second ask starts nothing'
    assert _tick(monkeypatch, dt.datetime(2026, 12, 5, 2, 10, tzinfo=dt.UTC)) != early


def test_before_local_hour_two_nothing_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _tick(monkeypatch, dt.datetime(2026, 12, 4, 1, 10, tzinfo=dt.UTC)) == []


def test_the_hour_is_the_libraries_own(monkeypatch: pytest.MonkeyPatch) -> None:
    assert [
        k for _kind, k in _tick(monkeypatch, dt.datetime(2026, 12, 4, 16, 10, tzinfo=dt.UTC))
    ] == [
        'library_graph:one:2026-12-04',
        'library_graph:two:2026-12-04',
    ]
    # 16:10 UTC is 01:10 the next day in Tokyo: too early there; an hour later it is 02:10 and the key is that day's
    assert _tick(monkeypatch, dt.datetime(2026, 12, 4, 16, 10, tzinfo=dt.UTC), 'Asia/Tokyo') == []
    started = _tick(monkeypatch, dt.datetime(2026, 12, 4, 17, 10, tzinfo=dt.UTC), 'Asia/Tokyo')
    assert [key for _kind, key in started] == [
        'library_graph:one:2026-12-05',
        'library_graph:two:2026-12-05',
    ]


def test_the_statistics_tick_keeps_its_hour_its_lock_and_its_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = (LIBRARY_STATISTICS_NIGHTLY, 'op.periodic.library_statistics')
    kwargs: dict[str, Any] = {'tick': library_statistics.tick, 'asked': asked}
    assert _tick(monkeypatch, dt.datetime(2026, 12, 4, 3, 10, tzinfo=dt.UTC), **kwargs) == []
    started = _tick(monkeypatch, dt.datetime(2026, 12, 4, 4, 10, tzinfo=dt.UTC), **kwargs)
    assert started == [
        ('library_statistics', 'library_statistics:one:2026-12-04'),
        ('library_statistics', 'library_statistics:two:2026-12-04'),
    ]
