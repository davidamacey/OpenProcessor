"""``GET {L}/memories`` marks the memories it returns as seen unless ``mark_seen`` is false: a screen that only
fills a chooser (the print dialog's source list) must not clear the "new" mark of a memory nobody looked at."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos.photo_reads import PictureRef
from src.schemas.curation.library_create import MemoriesQuery
from src.services.library.memories import detail
from src.services.library.memories.eligibility import Eligibility
from src.services.library.memories.shown_titles import ShownTitles
from tests._fake_args import fake_session


PROJECT = uuid.UUID(int=9)


def _row(key: int) -> Any:
    return SimpleNamespace(
        entity_key=key,
        entity_id=uuid.UUID(int=key),
        kind='period',
        name=f'Memory {key}',
        subtitle=None,
        description=None,
        period_start=dt.date(2020, 1, key),
        period_end=dt.date(2020, 1, key + 1),
        mood=None,
        state='suggested',
        seen_at=None,
        stage='ready',
        n_new_photos=0,
    )


@pytest.fixture
def marked(monkeypatch: pytest.MonkeyPatch) -> list[list[int]]:
    marks: list[list[int]] = []

    async def eligibility(*_a: Any) -> Eligibility:
        return Eligibility((), {})

    async def list_page(*_a: Any, **_k: Any) -> list[Any]:
        return [_row(1), _row(2)]

    async def counts(*_a: Any) -> dict[int, int]:
        return {1: 4, 2: 4}

    async def covers(*_a: Any) -> dict[int, int]:
        return {1: 101, 2: 102}

    async def pin(_s: Any, _keys: Any) -> dict[int, PictureRef]:
        return {
            101: PictureRef('a' * 32, 'aaaaaaaaaaaa'),
            102: PictureRef('b' * 32, 'bbbbbbbbbbbb'),
        }

    async def total(*_a: Any, **_k: Any) -> tuple[int, bool]:
        return 2, False

    async def kind_counts(*_a: Any, **_k: Any) -> dict[str, int]:
        return {'period': 2}

    async def mark_seen(_s: Any, _p: Any, keys: list[int], _now: Any) -> None:
        marks.append(list(keys))

    async def values(*_a: Any) -> Any:
        return SimpleNamespace(language='en', time_zone='UTC')

    async def picks(*_a: Any) -> list[Any]:
        return []

    async def as_stored(*_a: Any) -> ShownTitles:
        return ShownTitles(None)

    monkeypatch.setattr(detail, 'shown_titles', as_stored)
    monkeypatch.setattr(detail, 'eligibility', eligibility)
    monkeypatch.setattr(detail, 'project_tx', lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(detail, 'project_api_base', lambda: '/api')
    monkeypatch.setattr(detail.views, 'list_page', list_page)
    monkeypatch.setattr(detail.views, 'eligible_covers', covers)
    monkeypatch.setattr(detail.views, 'total', total)
    monkeypatch.setattr(detail.views, 'kind_counts', kind_counts)
    monkeypatch.setattr(detail.eligible_reads, 'eligible_counts', counts)
    monkeypatch.setattr(detail.photo_reads, 'pin_pictures', pin)
    monkeypatch.setattr(detail.writes, 'mark_seen', mark_seen)
    monkeypatch.setattr(detail.library_settings, 'read_values', values)
    monkeypatch.setattr(detail.library_settings, 'day_of', lambda _values: dt.date(2026, 6, 20))
    monkeypatch.setattr(detail.memory_surfaced, 'picks_of_days', picks)
    return marks


def _list(query: MemoriesQuery) -> Any:
    return asyncio.run(detail.list_memories(fake_session(), PROJECT, query))


def test_the_list_marks_what_it_returns_as_seen_by_default(marked: list[list[int]]) -> None:
    answer = _list(MemoriesQuery(limit=10))
    assert [m.is_new for m in answer.memories] == [True, True]
    assert marked == [[1, 2]]


def test_the_list_marks_nothing_when_mark_seen_is_false(marked: list[list[int]]) -> None:
    answer = _list(MemoriesQuery(limit=10, mark_seen=False))
    assert [m.is_new for m in answer.memories] == [True, True]
    assert marked == []
