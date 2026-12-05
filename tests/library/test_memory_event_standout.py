"""The event producer makes no memory of an ordinary day and one of an outing, from stand-in reads. The rule
itself is in ``tests/domain/test_event_standout.py``; the statements are planned in
``tests/db/test_memory_plans.py``."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.repos import library_memory_person_reads as person_reads, library_memory_reads as reads
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library.memories import candidates
from src.services.library.memories.candidate_types import BuildContext
from src.services.library.memories.eligibility import Eligibility


if TYPE_CHECKING:
    import pytest

DAY0 = dt.datetime(2026, 5, 1, 10, 0, tzinfo=dt.UTC)
PROFILE = MemoriesProfileBody.model_validate(
    {'minimums': {'event_photos': 1, 'event_median_factor': 0, 'event': 1}}
)


def _row(key: int, day: int, *, away: bool = False, photos: int = 20) -> reads.EventRow:
    start = DAY0 + dt.timedelta(days=day)
    return reads.EventRow(
        key, 'event', start, start + dt.timedelta(hours=2), photos, None, away, None
    )


def _run(monkeypatch: pytest.MonkeyPatch, rows: list[reads.EventRow]) -> list[str]:
    async def event_rows(
        _s: Any, _p: Any, kind: str, after: Any, _limit: int
    ) -> list[reads.EventRow]:
        return [] if kind == 'trip' or after is not None else rows

    async def median(*_a: Any) -> float:
        return 0.0

    async def named(*_a: Any) -> dict[int, person_reads.EventPeople]:
        return {}

    async def counts(_s: Any, _p: Any, keys: Any, *_a: Any) -> dict[int, int]:
        return dict.fromkeys(keys, 20)

    monkeypatch.setattr(reads, 'event_rows', event_rows)
    monkeypatch.setattr(reads, 'median_event_size', median)
    monkeypatch.setattr(reads, 'eligible_counts', counts)
    monkeypatch.setattr(person_reads, 'people_of_events', named)
    ctx = BuildContext(uuid.uuid4(), PROFILE, dt.date(2026, 7, 1), Eligibility(('s.x',), {}))
    found = asyncio.run(candidates.events(SimpleNamespace(), ctx))  # type: ignore[arg-type]
    return [c.subject for c in found]


def test_a_library_of_routine_days_makes_no_event_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _run(monkeypatch, [_row(100 + d, d) for d in range(30)]) == []


def test_an_outing_among_routine_days_makes_one_event_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [_row(100 + d, d) for d in range(30)] + [_row(1, 40, away=True)]
    assert _run(monkeypatch, rows) == ['event:1']
