"""The memories list carries ``surfaced`` (why it is shown today) for a memory the daily pick chose on the
library's day, the same reason sentence Today serves; null for one shown another day or never (audit N9,
INTERFACE row ``MemoryCard``). The database scenario is pending the wave run."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.repos.memory_surfaced import Pick
from src.db.repos.photo_reads import PictureRef
from src.domain.memory_words import SURFACED_LABEL, reason_sentence
from src.schemas.curation.library_create import MemoriesQuery
from src.services.library.memories import detail
from src.services.library.memories.eligibility import Eligibility
from src.services.library.memories.shown_titles import ShownTitles
from src.services.privacy.redact_boxes import PhotoRedaction
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import pytest

PROJECT = uuid.UUID(int=9)
DAY = dt.date(2026, 6, 20)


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


def test_the_list_sets_surfaced_only_for_a_memory_picked_on_the_librarys_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[list[dt.date]] = []

    async def eligibility(*_a: Any) -> Eligibility:
        return Eligibility((), {})

    async def list_page(*_a: Any, **_k: Any) -> list[Any]:
        return [_row(1), _row(2), _row(3)]

    async def counts(*_a: Any) -> dict[int, int]:
        return {1: 4, 2: 4, 3: 4}

    async def covers(*_a: Any) -> dict[int, int]:
        return {1: 101, 2: 102, 3: 103}

    async def pin(_s: Any, _keys: Any) -> dict[int, PictureRef]:
        return {k: PictureRef(c * 32, c * 12) for k, c in ((101, 'a'), (102, 'b'), (103, 'c'))}

    async def total(*_a: Any, **_k: Any) -> tuple[int, bool]:
        return 3, False

    async def kind_counts(*_a: Any, **_k: Any) -> dict[str, int]:
        return {'period': 3}

    async def mark_seen(*_a: Any, **_k: Any) -> None:
        return None

    async def values(*_a: Any) -> Any:
        return SimpleNamespace(language='en', time_zone='UTC')

    async def picks(_s: Any, _p: Any, days: list[dt.date]) -> list[Pick]:
        asked.append(list(days))
        return [Pick(DAY, 2, 0, 'new', None)]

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
    monkeypatch.setattr(detail.library_settings, 'day_of', lambda _values: DAY)
    monkeypatch.setattr(detail.memory_surfaced, 'picks_of_days', picks)

    answer = asyncio.run(detail.list_memories(fake_session(), PROJECT, MemoriesQuery(limit=10)))

    assert asked == [[DAY]]  # one read for the page, for the library's day
    by_title = {m.title: m.surfaced for m in answer.memories}
    assert by_title['Memory 1'] is None
    assert by_title['Memory 3'] is None
    shown = by_title['Memory 2']
    assert shown is not None
    assert shown.label == SURFACED_LABEL['en']
    assert shown.value == reason_sentence('en', 'new', 'period', None)


def test_a_card_is_recurring_when_its_period_is_a_week_that_comes_back_each_year(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(detail, 'project_api_base', lambda: '/api')
    kinds = ('on_this_day', 'tradition', 'period', 'trip')
    recurring = {}
    for kind in kinds:
        row = _row(1)
        row.kind = kind
        recurring[kind] = detail.memory_card(
            row, ShownTitles(None), 4, PictureRef('a' * 32, 'a' * 12), PhotoRedaction()
        ).recurring
    assert recurring == {'on_this_day': True, 'tradition': True, 'period': False, 'trip': False}


def test_a_card_says_when_its_title_already_names_the_period_year(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(detail, 'project_api_base', lambda: '/api')
    flags = {}
    for title in ('December 22, 2020', 'Trip, December 2020', 'Salt air'):
        row = _row(1)
        row.name = title
        flags[title] = detail.memory_card(
            row, ShownTitles(None), 4, PictureRef('a' * 32, 'a' * 12), PhotoRedaction()
        ).title_is_date
    assert flags == {'December 22, 2020': True, 'Trip, December 2020': True, 'Salt air': False}
