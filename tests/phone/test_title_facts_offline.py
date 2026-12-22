"""The facts a memory's title draft is asked for: places, named people, season and event words (chapter 17 INTERFACE
section 7). One set read per kind for a page of memories, never one per memory; offline, with the reads replaced."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos import library_memory_title_facts as reads, phone_hints as repo
from src.domain.seasons import season_of
from src.services.library.memories.eligibility import Eligibility
from src.services.phone import title_facts
from tests._fake_args import fake_as, fake_session


def _memory(key: int, start: dt.date, end: dt.date, event: int | None = None) -> repo.WantingMemory:
    return repo.WantingMemory(key, uuid.uuid4(), 'trip', start, end, 3, event)


@pytest.mark.parametrize(
    ('start', 'end', 'southern', 'expected'),
    [
        (dt.date(2026, 6, 10), dt.date(2026, 6, 14), False, 'summer'),
        (dt.date(2026, 6, 10), dt.date(2026, 6, 14), True, 'winter'),
        (dt.date(2025, 12, 28), dt.date(2026, 2, 3), False, 'winter'),
        (dt.date(2026, 4, 1), dt.date(2026, 4, 9), False, 'spring'),
        (dt.date(2026, 10, 1), dt.date(2026, 10, 9), False, 'autumn'),
        (dt.date(2026, 6, 1), dt.date(2026, 9, 9), False, None),
    ],
)
def test_the_season_is_named_only_when_the_whole_span_is_in_one(
    start: dt.date, end: dt.date, southern: bool, expected: str | None
) -> None:
    assert season_of(start, end, southern=southern) == expected


def test_a_town_is_named_first_then_its_region_then_its_country() -> None:
    rows = [
        reads.PlaceOfMemory(1, 'Lisbon', 'LI', 'PT', 9),
        reads.PlaceOfMemory(1, None, '14', 'PT', 4),
        reads.PlaceOfMemory(1, None, None, 'ES', 2),
        reads.PlaceOfMemory(1, 'Lisbon', 'LI', 'PT', 1),
    ]
    words = title_facts.place_words(rows, {('PT', '14'): 'Lisboa District'})
    assert words == ['Lisbon', 'Lisboa District', 'Spain']


def test_the_facts_hold_the_words_read_for_the_memory() -> None:
    memory = _memory(5, dt.date(2026, 6, 10), dt.date(2026, 6, 14))
    facts = title_facts.facts_of(
        memory, places=['Lisbon'], people=['Ana'], events=['city break'], southern=False
    ).model_dump()
    assert facts['places'] == ['Lisbon']
    assert facts['people'] == ['Ana']
    assert facts['events'] == ['city break']
    assert facts['season'] == 'summer'
    assert facts['period'] == 'June 2026'
    assert facts['days'] == 5
    assert not [k for k in facts if k.endswith('_key')]


def test_a_page_of_memories_is_read_with_one_statement_of_each_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    async def places(_s: Any, _p: Any, keys: Any, _w: Any, _q: Any) -> list[Any]:
        calls.append('places')
        return [reads.PlaceOfMemory(keys[0], 'Lisbon', None, 'PT', 3)]

    async def people(_s: Any, _p: Any, keys: Any, _w: Any, _q: Any) -> list[Any]:
        calls.append('people')
        return [reads.PersonOfMemory(keys[1], 'Ana', 2)]

    async def meanings(_s: Any, event_keys: Any) -> dict[int, list[Any]]:
        calls.append('meanings')
        assert list(event_keys) == [90]
        row = SimpleNamespace(name='city_break', meaning_kind='event_kind')
        return {90: [row]}

    async def admin1(_s: Any, _pairs: Any) -> dict[Any, str]:
        calls.append('admin1')
        return {}

    async def settings(_s: Any, _p: Any) -> Any:
        return SimpleNamespace(location_policy='store')

    async def language(_s: Any, _p: Any) -> str:
        return 'en'

    async def meaning_set() -> None:
        return None

    monkeypatch.setattr(title_facts.reads, 'places_of', places)
    monkeypatch.setattr(title_facts.reads, 'people_of', people)
    monkeypatch.setattr(title_facts.meaning_reads, 'meanings_of_events', meanings)
    monkeypatch.setattr(title_facts.place_reads, 'admin1_names', admin1)
    monkeypatch.setattr(title_facts.settings_repo, 'get_settings', settings)
    monkeypatch.setattr(title_facts, '_language', language)
    monkeypatch.setattr(title_facts, '_meaning_set', meaning_set)
    page = [
        _memory(1, dt.date(2026, 6, 10), dt.date(2026, 6, 14), 90),
        _memory(2, dt.date(2026, 6, 10), dt.date(2026, 6, 14)),
        _memory(3, dt.date(2026, 7, 1), dt.date(2026, 7, 2)),
    ]
    eligible = fake_as(Eligibility, SimpleNamespace(where=('s.x',), params={}))
    found = asyncio.run(title_facts.read(fake_session(), uuid.uuid4(), page, eligible))
    assert sorted(calls) == [
        'meanings',
        'people',
        'places',
    ]  # no admin1 read: every place has a town
    assert found[1].places == ['Lisbon']
    assert found[1].events == ['city_break']
    assert found[2].people == ['Ana']
    assert found[2].places == []
    assert found[3].people == []
    assert found[3].events == []


def test_the_location_policy_drop_serves_no_place(monkeypatch: pytest.MonkeyPatch) -> None:
    async def never(*_a: Any) -> list[Any]:
        raise AssertionError('places are not read under the policy drop')

    async def no_people(*_a: Any) -> list[Any]:
        return []

    async def no_meanings(*_a: Any) -> dict[int, list[Any]]:
        return {}

    async def settings(_s: Any, _p: Any) -> Any:
        return SimpleNamespace(location_policy='drop')

    async def language(_s: Any, _p: Any) -> str:
        return 'en'

    monkeypatch.setattr(title_facts.reads, 'places_of', never)
    monkeypatch.setattr(title_facts.reads, 'people_of', no_people)
    monkeypatch.setattr(title_facts.meaning_reads, 'meanings_of_events', no_meanings)
    monkeypatch.setattr(title_facts.settings_repo, 'get_settings', settings)
    monkeypatch.setattr(title_facts, '_language', language)
    eligible = fake_as(Eligibility, SimpleNamespace(where=(), params={}))
    page = [_memory(1, dt.date(2026, 6, 10), dt.date(2026, 6, 14))]
    found = asyncio.run(title_facts.read(fake_session(), uuid.uuid4(), page, eligible))
    assert found[1].places == []


def test_the_statements_read_a_page_of_memories_through_the_eligible_members() -> None:
    for sql in (reads.places_sql(['s.visible']), reads.people_sql(['s.visible'])):
        assert 'm.entity_key = ANY(CAST(:entities AS bigint[]))' in sql
        assert 'AND s.visible' in sql
        assert 'OFFSET' not in sql
