"""A month memory is chosen from its standout events: which events a month names and which photos they
hold, from stand-in reads. The pure choice is in ``tests/domain/test_period_pool.py`` and
``tests/library/test_memory_curate.py``; the statements are planned in ``tests/db/test_memory_plans.py``."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.repos import library_memory_person_reads as person_reads, library_memory_reads as reads
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library import event_standout
from src.services.library.memories import candidates, shots
from src.services.library.memories.candidate_types import BuildContext, Candidate
from src.services.library.memories.eligibility import Eligibility
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import pytest

DAY0 = dt.datetime(2026, 1, 1, 10, 0, tzinfo=dt.UTC)
TODAY = dt.date(2026, 12, 20)


def _row(key: int, day: int, *, away: bool = False, photos: int = 40) -> reads.EventRow:
    start = DAY0 + dt.timedelta(days=day)
    return reads.EventRow(
        key, 'event', start, start + dt.timedelta(hours=2), photos, None, away, None
    )


def _candidates(monkeypatch: pytest.MonkeyPatch, rows: list[reads.EventRow]) -> list[Candidate]:
    async def event_rows(
        _s: Any, _p: Any, kind: str, after: Any, _limit: int
    ) -> list[reads.EventRow]:
        return [] if kind == 'trip' or after is not None else rows

    async def nothing(*_a: Any) -> dict[int, person_reads.EventPeople]:
        return {}

    async def median(*_a: Any) -> float:
        return 0.0

    async def bounds(*_a: Any) -> tuple[dt.datetime, dt.datetime]:
        return DAY0, DAY0 + dt.timedelta(days=300)

    async def months(*_a: Any) -> dict[tuple[int, int], int]:
        return {(2026, 3): 200, (2026, 4): 200}

    async def no_graph(*_a: Any) -> dict[int, Any]:
        return {}

    monkeypatch.setattr(event_standout, 'graph_of', no_graph)
    monkeypatch.setattr(reads, 'event_rows', event_rows)
    monkeypatch.setattr(reads, 'median_event_size', median)
    monkeypatch.setattr(reads, 'taken_bounds', bounds)
    monkeypatch.setattr(reads, 'month_counts', months)
    monkeypatch.setattr(person_reads, 'people_of_events', nothing)
    monkeypatch.setattr(reads, 'utility_counts', nothing)
    ctx = BuildContext(uuid.uuid4(), MemoriesProfileBody(), TODAY, Eligibility(('s.x',), {}))
    return asyncio.run(candidates.period_candidates(fake_session(SimpleNamespace()), ctx))


def test_a_month_names_its_standout_events_and_a_quiet_month_names_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [_row(100 + d, d) for d in range(0, 120, 2)]  # routine days
    rows += [_row(1, 70, away=True), _row(2, 71, away=True)]  # March 12 and 13: one run
    months = {c.period_start.month: c for c in _candidates(monkeypatch, rows)}
    assert months[3].featured_entities == (1, 2)
    assert months[4].featured_entities == ()


def test_a_year_is_chosen_from_all_its_photos(monkeypatch: pytest.MonkeyPatch) -> None:
    async def months(*_a: Any) -> dict[tuple[int, int], int]:
        return {(2026, m): 200 for m in range(1, 12)}

    monkeypatch.setattr(reads, 'month_counts', months)
    found = _candidates(monkeypatch, [_row(1, 70, away=True)])
    assert {c.facts['unit'] for c in found} <= {'month', 'year'}
    assert all(c.featured_entities is None for c in found if c.facts['unit'] == 'year')


def _featured(c: Candidate) -> frozenset[int] | None:
    session: Any = SimpleNamespace()
    return asyncio.run(shots.featured_photos(session, uuid.uuid4(), c, Eligibility(('s.x',), {})))


def test_the_photos_of_a_months_events_are_read_once_and_a_plain_candidate_reads_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[list[int]] = []

    async def members(_s: Any, _p: Any, keys: Any, *_a: Any) -> list[tuple[int, int]]:
        asked.append(list(keys))
        return [(1, 10), (1, 11), (2, 12)]

    monkeypatch.setattr(reads, 'eligible_members', members)
    base = Candidate('period', 'p', DAY0.date(), DAY0.date(), 5)
    quiet = replace(base, featured_entities=())
    month = replace(base, featured_entities=(1, 2))
    assert _featured(base) is None
    assert _featured(quiet) == frozenset()
    assert _featured(month) == frozenset({10, 11, 12})
    assert asked == [[1, 2]]
