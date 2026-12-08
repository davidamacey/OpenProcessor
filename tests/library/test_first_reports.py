"""A library that holds photos gets its first statistics snapshot and its first health check by itself: when a
photo run ends, and on the assignment tick for photos that came by upload. Offline: the job queue is a recorder
and the reads are stubbed; the statements are the ones the statistics and health screens already plan."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.services.library import first_reports
from src.services.periodic import library_person_assign as assign_tick


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.uuid4()
RUN = uuid.uuid4()
NOW = 1_000_000_000.0
HOUR = int(NOW // first_reports.RETRY_S)
STATISTICS, HEALTH = 'library_statistics', 'library_health'


def test_a_library_with_photos_and_neither_result_wants_both() -> None:
    assert first_reports.wanted(photos=3, has_snapshot=False, health_ran=False) == [
        STATISTICS,
        HEALTH,
    ]


def test_a_library_with_no_photo_wants_nothing() -> None:
    assert first_reports.wanted(photos=0, has_snapshot=False, health_ran=False) == []


@pytest.mark.parametrize(
    ('has_snapshot', 'health_ran', 'kinds'),
    [(True, False, [HEALTH]), (False, True, [STATISTICS]), (True, True, [])],
)
def test_a_kind_with_a_result_is_not_asked_for_again(
    has_snapshot: bool, health_ran: bool, kinds: list[str]
) -> None:
    got = first_reports.wanted(photos=9, has_snapshot=has_snapshot, health_ran=health_ran)
    assert got == kinds


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []

    async def start(project_id: Any, kind: str, key: str, **kwargs: Any) -> bool:
        calls.append((project_id, kind, key, kwargs))
        return True

    monkeypatch.setattr(first_reports, 'start_job_or_busy', start)
    return calls


def _wants(monkeypatch: pytest.MonkeyPatch, kinds: list[str]) -> None:
    async def read(_project: Any) -> list[str]:
        return kinds

    monkeypatch.setattr(first_reports, 'read_wanted', read)


@pytest.mark.asyncio
async def test_a_run_end_starts_each_missing_first_job_keyed_by_the_run(
    monkeypatch: pytest.MonkeyPatch, started: list[tuple[Any, ...]]
) -> None:
    _wants(monkeypatch, [STATISTICS, HEALTH])
    assert await first_reports.start_after_run(PROJECT, RUN)
    own = {'requested_by': first_reports.REQUESTER}
    assert started == [
        (PROJECT, STATISTICS, f'{STATISTICS}:first:run:{RUN}', {**own, 'parent_job_id': RUN}),
        (PROJECT, HEALTH, f'{HEALTH}:first:run:{RUN}', {**own, 'parent_job_id': RUN}),
    ]


@pytest.mark.asyncio
async def test_a_run_end_of_a_library_with_both_results_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, started: list[tuple[Any, ...]]
) -> None:
    _wants(monkeypatch, [])
    assert not await first_reports.start_after_run(PROJECT, RUN)
    assert started == []


@pytest.mark.asyncio
async def test_the_tick_keys_the_start_by_library_and_hour(
    monkeypatch: pytest.MonkeyPatch, started: list[tuple[Any, ...]]
) -> None:
    _wants(monkeypatch, [HEALTH])
    assert await first_reports.start_on_tick(PROJECT, 'home', NOW)
    assert started == [
        (PROJECT, HEALTH, f'{HEALTH}:first:home:{HOUR}', {'requested_by': first_reports.REQUESTER})
    ]


@pytest.mark.asyncio
async def test_a_refused_start_is_not_a_start(monkeypatch: pytest.MonkeyPatch) -> None:
    async def busy(*_a: Any, **_k: Any) -> bool:
        return False

    monkeypatch.setattr(first_reports, 'start_job_or_busy', busy)
    _wants(monkeypatch, [STATISTICS])
    assert not await first_reports.start_after_run(PROJECT, RUN)


# --- the assignment tick asks one slot in four ------------------------------------------------------


@pytest.fixture
def tick_asks(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The assignment tick of one library with nothing to place, recording when it asks for first jobs."""
    asked: list[float] = []

    @asynccontextmanager
    async def held(*_a: Any) -> AsyncIterator[bool]:
        yield True

    async def no(*_a: Any, **_k: Any) -> bool:
        return False

    async def first(_project: Any, _slug: str, now: float) -> bool:
        asked.append(now)
        return True

    project = SimpleNamespace(id=PROJECT, slug='home', record=SimpleNamespace(kind='library'))
    monkeypatch.setattr(assign_tick, 'tick_lock', held)
    monkeypatch.setattr(assign_tick, 'read_tick_projects', lambda: [project])
    monkeypatch.setattr(assign_tick, 'has_pending', no)
    monkeypatch.setattr(assign_tick.chain, 'start_on_tick', no)
    monkeypatch.setattr(assign_tick.face_thumbs, 'start_on_tick', no)
    monkeypatch.setattr(first_reports, 'start_on_tick', first)
    return asked


@pytest.mark.asyncio
async def test_the_assignment_tick_asks_for_first_jobs_on_one_slot_in_four(
    tick_asks: list[float],
) -> None:
    on_slot = float(assign_tick.ASSIGN_SLOT_S * first_reports.FIRST_CHECK_SLOTS * 10)
    report = await assign_tick.tick(now=on_slot)
    assert tick_asks == [on_slot]
    assert report.done == ['home']
    await assign_tick.tick(now=on_slot + assign_tick.ASSIGN_SLOT_S)
    assert tick_asks == [on_slot]
