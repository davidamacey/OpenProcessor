"""The Events list's notable keys drop an event of too few photos, from stand-in reads. The rule is in
``tests/domain/test_event_standout.py``; the list against a database is in ``test_events_lists.py``."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.repos import library_memory_person_reads as person_reads, library_memory_reads as reads
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library import event_lists, event_standout
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import pytest

DAY0 = dt.datetime(2026, 5, 1, 10, 0, tzinfo=dt.UTC)


def _row(key: int, day: int, photos: int, *, away: bool = False) -> reads.EventRow:
    start = DAY0 + dt.timedelta(days=day)
    return reads.EventRow(
        key, 'event', start, start + dt.timedelta(hours=2), photos, None, away, None
    )


def _keys(monkeypatch: pytest.MonkeyPatch, body: MemoriesProfileBody) -> list[int]:
    rows = [_row(100 + d, d, 20) for d in range(30)]
    rows += [_row(1, 40, 1, away=True), _row(2, 41, 12, away=True), _row(3, 42, 7, away=True)]

    async def event_rows(
        _s: Any, _p: Any, kind: str, after: Any, _limit: int
    ) -> list[reads.EventRow]:
        return [] if kind == 'trip' or after is not None else rows

    async def nobody(*_a: Any) -> dict[int, person_reads.EventPeople]:
        return {}

    async def profile(*_a: Any) -> MemoriesProfileBody:
        return body

    monkeypatch.setattr(reads, 'event_rows', event_rows)
    monkeypatch.setattr(person_reads, 'people_of_events', nobody)
    monkeypatch.setattr(reads, 'utility_counts', nobody)

    async def no_graph(*_a: Any) -> dict[int, Any]:
        return {}

    monkeypatch.setattr(event_lists, 'load_profile', profile)
    monkeypatch.setattr(event_standout, 'graph_of', no_graph)
    return asyncio.run(
        event_lists._notable_keys(fake_session(SimpleNamespace()), uuid.uuid4(), frozenset())
    )


def test_the_list_holds_no_outing_of_fewer_photos_than_the_moments_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _keys(monkeypatch, MemoriesProfileBody()) == [2]


def test_the_floor_is_the_memories_event_moments_knob(monkeypatch: pytest.MonkeyPatch) -> None:
    body = MemoriesProfileBody.model_validate({'minimums': {'event_moments': 7}})
    assert _keys(monkeypatch, body) == [2, 3]
    body = MemoriesProfileBody.model_validate({'minimums': {'event_moments': 1}})
    assert _keys(monkeypatch, body) == [1, 2, 3]
