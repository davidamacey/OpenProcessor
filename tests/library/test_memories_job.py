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
from tests._fake_args import fake_project_record, fake_session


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


def _profile(monkeypatch: pytest.MonkeyPatch, **minimums: int) -> None:
    """The library's memories profile with these minimums changed (a session and a transaction of no database)."""
    from src.schemas.curation.memories_profile import MemoriesProfileBody

    body = MemoriesProfileBody.model_validate({'minimums': minimums})

    async def load(_session: Any, _project: Any) -> MemoriesProfileBody:
        return body

    @asynccontextmanager
    async def tx(_session: Any, _project: Any) -> AsyncIterator[None]:
        yield

    monkeypatch.setattr(job, 'load_profile', load)
    monkeypatch.setattr(job, 'project_tx', tx)


def _builds(monkeypatch: pytest.MonkeyPatch, counts: tuple[int, int, int] = (3, 1, 2)) -> list[str]:
    """Every kind answers ``(candidates, created, rebuilt)``."""
    made: list[str] = []

    async def build(_project: Any, kind: str, _producer: Any, **_k: Any) -> KindResult:
        made.append(kind)
        return KindResult(kind, *counts)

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
        asyncio.run(job.start_build(fake_session(), PROJECT, None))
    assert refused.value.status_code == 409
    assert 'memories_disabled' in str(refused.value.detail)


def test_a_kind_no_producer_makes_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _enabled(monkeypatch, True)
    with pytest.raises(RequestRejectedError) as refused:
        asyncio.run(job.start_build(fake_session(), PROJECT, ['prompt']))
    assert refused.value.status_code == 422


def test_the_route_queues_the_job_for_the_kinds_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    _enabled(monkeypatch, True)
    asked: dict[str, Any] = {}

    async def start(_session: Any, kind: str, project: Any, **fields: Any) -> Any:
        asked.update(kind=kind, project=project, **fields)
        return SimpleNamespace(job=SimpleNamespace(id=uuid.UUID(int=9)))

    monkeypatch.setattr(job, 'start_job', start)
    got = asyncio.run(job.start_build(fake_session(), PROJECT, ['period']))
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


def test_a_build_that_made_memories_says_so_and_counts_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enabled(monkeypatch, True)
    _bound(monkeypatch)
    _builds(monkeypatch)
    result = asyncio.run(job.run_memories_job(_ctx(['period', 'trip'], lambda: False)))
    assert result['outcome'] == 'made'
    assert (result['created'], result['rebuilt'], result['candidates']) == (2, 4, 6)


def test_a_library_with_too_few_photos_says_so_plainly(monkeypatch: pytest.MonkeyPatch) -> None:
    # no kind found enough eligible photos to reach its minimum: nothing is made and nothing is wrong
    _enabled(monkeypatch, True)
    _bound(monkeypatch)
    _profile(monkeypatch)
    _builds(monkeypatch, (0, 0, 0))
    result = asyncio.run(job.run_memories_job(_ctx(None, lambda: False)))
    assert result['outcome'] == 'too_few_photos'
    assert result['sentence'] == (
        'Not enough photos yet: a memory needs at least 8 photos taken close together in time and place.'
    )
    assert (result['created'], result['rebuilt'], result['candidates']) == (0, 0, 0)


def test_the_minimum_in_the_sentence_is_the_fewest_the_librarys_profile_asks_of_any_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enabled(monkeypatch, True)
    _bound(monkeypatch)
    _profile(
        monkeypatch,
        on_this_day=5,
        trip=20,
        event=20,
        event_moments=6,
        person=30,
        group=20,
        last_seen=9,
    )
    _builds(monkeypatch, (0, 0, 0))
    result = asyncio.run(job.run_memories_job(_ctx(None, lambda: False)))
    assert 'at least 5 photos' in result['sentence']


def test_the_other_outcomes_are_served_with_their_own_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enabled(monkeypatch, True)
    _bound(monkeypatch)
    _builds(monkeypatch, (3, 1, 2))
    made = asyncio.run(job.run_memories_job(_ctx(['period', 'trip'], lambda: False)))
    assert made['sentence'] == 'Made 2 memories.'
    _builds(monkeypatch, (3, 0, 2))
    updated = asyncio.run(job.run_memories_job(_ctx(['trip'], lambda: False)))
    assert updated['sentence'] == 'Updated 2 memories.'
    _builds(monkeypatch, (3, 0, 0))
    assert 'up to date' in asyncio.run(job.run_memories_job(_ctx(None, lambda: False)))['sentence']


def test_a_build_that_finds_everything_already_made_is_up_to_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enabled(monkeypatch, True)
    _bound(monkeypatch)
    _builds(monkeypatch, (3, 0, 0))
    result = asyncio.run(job.run_memories_job(_ctx(None, lambda: False)))
    assert result['outcome'] == 'up_to_date'


def test_a_build_reports_zero_of_n_before_its_first_kind_and_one_per_kind_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enabled(monkeypatch, True)
    _bound(monkeypatch)
    _builds(monkeypatch)
    seen: list[tuple[int, int | None, str | None]] = []

    async def progress(
        done: int, total: int | None = None, stage: str | None = None, *_a: Any, **_k: Any
    ) -> None:
        seen.append((done, total, stage))

    ctx = _ctx(['period', 'trip'], lambda: False)
    ctx.progress = progress
    asyncio.run(job.run_memories_job(ctx))
    assert seen == [(0, 2, 'memories'), (1, 2, 'memories'), (2, 2, 'memories')]


def test_a_job_that_starts_with_memories_off_says_so_in_its_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enabled(monkeypatch, False)
    _bound(monkeypatch)
    _builds(monkeypatch)
    result = asyncio.run(job.run_memories_job(_ctx(None, lambda: False)))
    assert result['outcome'] == 'memories_off'
    assert result['sentence'] == 'Memories are switched off in the library settings.'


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
    assert result['outcome'] == 'paused'


def _tick(
    monkeypatch: pytest.MonkeyPatch, on: set[str]
) -> tuple[list[tuple[str, str]], TickReport]:
    started: list[tuple[str, str]] = []
    now = dt.datetime(2026, 11, 24, 3, 0, tzinfo=dt.UTC)

    def project(slug: str, kind: str) -> TickProject:
        return TickProject(
            uuid.uuid5(PROJECT, slug), slug, 1, fake_project_record(SimpleNamespace(kind=kind))
        )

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
