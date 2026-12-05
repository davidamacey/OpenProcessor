"""The memories job and its nightly tick without a database: nothing starts while ``memories_enabled`` is
off, a build is sliced per kind in the producers' order and stops between slices when it is paused, and the
tick starts one job a night for each library whose memories are on."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.config.advisory_locks import LIBRARY_MEMORIES_NIGHTLY
from src.core.exceptions import RequestRejectedError
from src.services.library import settings
from src.services.library.memories import job
from src.services.library.memories.builder import KindResult
from src.services.library.memories.cleanup import Cleaned
from src.services.periodic import library_memories as tick_module
from src.services.periodic.runner import TickProject, TickReport


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

PROJECT = uuid.UUID(int=7)


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _enabled(monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
    async def fake(*_a: Any, **_k: Any) -> bool:
        return on

    monkeypatch.setattr(job, 'memories_enabled', fake)
    monkeypatch.setattr(job, 'async_session_factory', lambda: _Session)


def _ctx(kinds: list[str] | None, cancelled: Callable[[], bool]) -> Any:
    async def progress(*_a: Any, **_k: Any) -> None:
        return None

    return SimpleNamespace(
        params={} if kinds is None else {'kinds': kinds}, cancelled=cancelled, progress=progress
    )


def _bound(monkeypatch: pytest.MonkeyPatch) -> None:
    @asynccontextmanager
    async def bound(_ctx: Any) -> AsyncIterator[uuid.UUID]:
        yield PROJECT

    monkeypatch.setattr(job, 'bound_job_project', bound)

    async def none() -> None:
        return None

    monkeypatch.setattr(job.document, 'load_set', none)
    monkeypatch.setattr(
        job, 'look_model', none
    )  # the look model has its own tests; it needs the text tower


def _builds(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    made: list[str] = []

    async def build(_project: Any, kind: str, _producer: Any, **_k: Any) -> KindResult:
        made.append(kind)
        return KindResult(kind, 3, 1, 2)

    async def no_clean(*_a: Any, **_k: Any) -> Cleaned:
        return Cleaned(
            {}, []
        )  # the clean-up's own tests: tests/library/test_memory_catalogue.py, tests/db/test_memory_cleanup.py

    monkeypatch.setattr(job, 'build_kind', build)
    monkeypatch.setattr(job, 'clean_memories', no_clean)
    return made


def test_the_route_refuses_while_memories_are_off(monkeypatch: pytest.MonkeyPatch) -> None:
    _enabled(monkeypatch, False)
    with pytest.raises(RequestRejectedError) as refused:
        asyncio.run(job.start_build(None, PROJECT, None))  # type: ignore[arg-type]
    assert refused.value.status_code == 409
    assert 'memories_disabled' in str(refused.value.detail)


def test_a_kind_no_producer_makes_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _enabled(monkeypatch, True)
    with pytest.raises(RequestRejectedError) as refused:
        asyncio.run(job.start_build(None, PROJECT, ['prompt']))  # type: ignore[arg-type]
    assert refused.value.status_code == 422


def test_the_route_queues_the_job_for_the_kinds_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    _enabled(monkeypatch, True)
    asked: dict[str, Any] = {}

    async def start(_session: Any, kind: str, project: Any, **fields: Any) -> Any:
        asked.update(kind=kind, project=project, **fields)
        return SimpleNamespace(job=SimpleNamespace(id=uuid.UUID(int=9)))

    monkeypatch.setattr(job, 'start_job', start)
    got = asyncio.run(job.start_build(None, PROJECT, ['period']))  # type: ignore[arg-type]
    assert got == str(uuid.UUID(int=9))
    assert (asked['kind'], asked['params']) == ('library_memories_build', {'kinds': ['period']})


def test_a_job_that_starts_while_memories_are_off_makes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enabled(monkeypatch, False)
    _bound(monkeypatch)
    made = _builds(monkeypatch)
    result = asyncio.run(job.run_memories_job(_ctx(None, lambda: False)))
    assert result['skipped'] == 'memories_disabled'
    assert made == []


def test_a_build_goes_kind_by_kind_in_the_producers_order(monkeypatch: pytest.MonkeyPatch) -> None:
    _enabled(monkeypatch, True)
    _bound(monkeypatch)
    made = _builds(monkeypatch)
    result = asyncio.run(job.run_memories_job(_ctx(['period', 'trip'], lambda: False)))
    assert made == ['trip', 'period']
    assert (result['created'], result['rebuilt']) == (2, 4)


def test_a_paused_build_stops_between_kinds(monkeypatch: pytest.MonkeyPatch) -> None:
    _enabled(monkeypatch, True)
    _bound(monkeypatch)
    made = _builds(monkeypatch)
    asked = {'n': 0}

    def after_the_first() -> bool:
        asked['n'] += 1
        return asked['n'] > 1

    result = asyncio.run(job.run_memories_job(_ctx(None, after_the_first)))
    assert len(made) == 1
    assert result['kinds'] == made


def _tick(
    monkeypatch: pytest.MonkeyPatch, on: set[str]
) -> tuple[list[tuple[str, str]], TickReport]:
    started: list[tuple[str, str]] = []
    now = dt.datetime(2026, 11, 24, 3, 0, tzinfo=dt.UTC)

    def project(slug: str, kind: str) -> TickProject:
        return TickProject(uuid.uuid5(PROJECT, slug), slug, 1, SimpleNamespace(kind=kind))  # type: ignore[arg-type]

    async def for_each(lock: int, body: Any, *, task: str) -> TickReport:
        assert (lock, task) == (LIBRARY_MEMORIES_NIGHTLY, 'op.periodic.library_memories')
        for p in (project('on', 'library'), project('off', 'library'), project('lab', 'workspace')):
            await body(p)
        return TickReport()

    async def moment(_session: Any, project_id: uuid.UUID, at: dt.datetime) -> Any:
        on_now = project_id in {uuid.uuid5(PROJECT, s) for s in on}
        return settings.moment_of(settings.values_of({'memories_enabled': on_now}), at)

    async def start(project_id: Any, kind: str, key: str) -> bool:
        started.append((kind, key))
        return True

    monkeypatch.setattr(tick_module, 'for_each_project', for_each)
    monkeypatch.setattr(tick_module.library_settings, 'local_moment', moment)
    monkeypatch.setattr(tick_module, 'start_job_or_busy', start)
    monkeypatch.setattr(tick_module, 'async_session_factory', lambda: _Session)
    return started, asyncio.run(tick_module.tick(now))


def test_the_nightly_tick_starts_one_job_for_each_library_with_memories_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started, _report = _tick(monkeypatch, {'on'})
    assert started == [('library_memories_build', 'library_memories:on:2026-11-24')]
