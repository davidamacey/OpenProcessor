"""Theme memories from stand-in reads: a generic, a person and a place scope, a meaning below the minimum
making none, a meaning off or with no scope making none, and the scoped pool a theme memory is read from.
The statements are planned in ``tests/db/test_theme_plans.py``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos import meaning_reads, theme_reads
from src.domain.place_names import PlaceNames
from src.schemas.curation.meaning_set import MeaningEntry, MeaningSetBody
from src.schemas.curation.memories_profile import MemoriesProfileBody, ThemeEvidence
from src.services.library.meanings.document import LoadedSet
from src.services.library.memories import builder, shots, themes
from src.services.library.memories.candidate_types import BuildContext, Candidate, Scope
from src.services.library.memories.eligibility import Eligibility
from tests._fake_args import fake_session


PROJECT = uuid.uuid4()
SNOW = 71
FIRST = dt.datetime(2019, 12, 1, 9, tzinfo=dt.UTC)
LAST = dt.datetime(2024, 2, 9, 17, tzinfo=dt.UTC)
EVERY_NAME = PlaceNames(places=True, towns=True, event_labels=True)


def entry(name: str = 'snow', scopes: list[str] | None = None, **more: Any) -> MeaningEntry:
    return MeaningEntry.model_validate(
        {
            'name': name,
            'kind': 'theme',
            'labels': {'en': name.title()},
            'phrases': ['a photo of snow', 'a snowy field'],
            'trend_scopes': ['generic', 'person', 'place'] if scopes is None else scopes,
            'mood': 'calm',
            'title_family': 'snow',
            **more,
        }
    )


def group(n: int, **more: Any) -> theme_reads.Group:
    return theme_reads.Group(SNOW, n, FIRST, LAST, **more)


class World:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.entries = [entry()]
        self.on = True
        self.generic: list[theme_reads.Group] = []
        self.people: list[theme_reads.Group] = []
        self.places: list[theme_reads.Group] = []
        self.asked: dict[str, Any] = {}
        monkeypatch.setattr(themes.document, 'load_set', self._load)
        monkeypatch.setattr(themes.status, 'current', self._current)
        monkeypatch.setattr(themes.meaning_reads, 'meaning_entities', self._stored)
        monkeypatch.setattr(themes.reads, 'generic_groups', self._generic)
        monkeypatch.setattr(themes.reads, 'person_groups', self._person)
        monkeypatch.setattr(themes.reads, 'place_groups', self._place)
        monkeypatch.setattr(themes.library_place_reads, 'admin1_names', self._regions)

    async def _load(self) -> LoadedSet:
        return LoadedSet(MeaningSetBody.model_construct(meanings=self.entries), 3)

    async def _current(self, *_a: Any) -> Any:
        return SimpleNamespace(on=self.on)

    async def _stored(self, *_a: Any) -> dict[str, Any]:
        return {
            e.name: meaning_reads.StoredMeaning(SNOW + i, 'theme', 'photo', True, 3)
            for i, e in enumerate(self.entries)
        }

    async def _generic(self, _s: Any, _p: Any, keys: Any, *_a: Any) -> list[theme_reads.Group]:
        self.asked['generic'] = list(keys)
        return [g for g in self.generic if g.meaning_key in keys]

    async def _person(self, _s: Any, _p: Any, keys: Any, *_a: Any, **k: Any) -> Any:
        self.asked['person'] = (list(keys), k)
        return [g for g in self.people if g.meaning_key in keys]

    async def _place(self, _s: Any, _p: Any, keys: Any, *_a: Any, **k: Any) -> Any:
        self.asked['place'] = (list(keys), k)
        return [g for g in self.places if g.meaning_key in keys]

    async def _regions(self, _s: Any, pairs: Any) -> dict[tuple[str, str], str]:
        self.asked['regions'] = list(pairs)
        return {('PT', '14'): 'Lisbon District'}


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return World(monkeypatch)


def run(names: PlaceNames = EVERY_NAME) -> list[Candidate]:
    ctx = BuildContext(
        PROJECT,
        MemoriesProfileBody(),
        dt.date(2026, 6, 4),
        Eligibility(('s.x',), {}),
        names=names,
    )
    return asyncio.run(themes.theme_candidates(fake_session(SimpleNamespace()), ctx))


def test_a_generic_theme_memory_spans_the_dates_of_its_matches(world: World) -> None:
    world.generic = [group(60)]
    (found,) = run()
    assert (found.kind, found.subject) == ('theme', 'theme:snow:generic')
    assert found.entity_key == SNOW
    assert found.scope is None
    assert (found.period_start, found.period_end) == (FIRST.date(), LAST.date())
    assert found.n_eligible == 60
    assert found.facts['meaning'] == 'snow'


def test_a_meaning_below_the_minimum_gives_none(world: World) -> None:
    world.generic = [group(MemoriesProfileBody().minimums.event - 1)]
    assert run() == []


def test_a_person_scope_has_a_memory_for_each_person_group(world: World) -> None:
    world.people = [
        group(35, person_key=8, person_name='Ana'),
        group(22, person_key=9, person_name='Bo'),
    ]
    found = run()
    assert [c.subject for c in found] == ['theme:snow:person:8', 'theme:snow:person:9']
    assert found[0].scope == Scope('person', person_key=8)
    assert found[0].facts['person'] == 'Ana'
    keys, args = world.asked['person']
    assert keys == [SNOW]
    assert args == {'min_photos': 20, 'top': 20}


def test_a_place_scope_names_the_town_else_the_region_else_the_country(world: World) -> None:
    world.places = [
        group(40, place='locality:2267057', country='PT', admin1='14', locality='Lisbon'),
        group(30, place='admin1:PT.14', country='PT', admin1='14'),
        group(25, place='country:CH', country='CH'),
    ]
    found = run()
    assert [c.facts['place'] for c in found] == ['Lisbon', 'Lisbon District', 'Switzerland']
    assert found[1].scope == Scope('place', place='admin1:PT.14')
    assert found[2].subject == 'theme:snow:place:country:CH'
    assert world.asked['regions'] == [('PT', '14')]  # one read, each region once


def test_a_place_scope_names_no_town_where_only_a_region_may_be_named(world: World) -> None:
    world.places = [
        group(40, place='locality:2267057', country='PT', admin1='14', locality='Lisbon')
    ]
    (found,) = run(PlaceNames(places=True))
    assert found.facts['place'] == 'Lisbon District'


def test_a_place_scope_makes_no_memory_where_no_place_may_be_named(world: World) -> None:
    world.places = [group(40, place='country:CH', country='CH')]
    assert run(PlaceNames()) == []
    assert world.asked['place'][0] == []


def test_only_the_scopes_a_meaning_names_are_read(world: World) -> None:
    world.entries = [entry(scopes=['person'])]
    world.people = [group(30, person_key=8, person_name='Ana')]
    run()
    assert world.asked['generic'] == []
    assert world.asked['place'][0] == []


def test_a_theme_with_no_scope_or_of_another_kind_makes_no_memory(world: World) -> None:
    world.entries = [entry(scopes=[]), entry('hiking', kind='event_kind')]
    world.generic = [group(60)]
    assert run() == []
    assert world.asked.get('generic', []) == []


def test_meanings_that_are_off_make_no_theme_memory(world: World) -> None:
    world.on = False
    world.generic = [group(60)]
    assert run() == []


def test_the_builder_takes_a_theme_memorys_mood_and_title_row_from_its_meaning() -> None:
    loaded = LoadedSet(MeaningSetBody.model_construct(meanings=[entry()]), 3)
    c = Candidate(
        'theme',
        'theme:snow:generic',
        FIRST.date(),
        LAST.date(),
        60,
        {'meaning': 'snow'},
        entity_key=SNOW,
    )
    view = asyncio.run(
        builder._meaning_view(fake_session(SimpleNamespace()), loaded, c, 'en', ThemeEvidence())
    )
    assert view.event_kind == 'snow'
    assert view.moods == ((1.0, 'calm'),)


def test_a_scoped_candidate_is_read_through_its_scope_not_its_meanings_photos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    async def scoped(_s: Any, _p: Any, meaning: int, **k: Any) -> list[int]:
        seen.update(meaning=meaning, **k)
        return [4, 5]

    monkeypatch.setattr(shots.theme_reads, 'scoped_photos', scoped)
    e = Eligibility(('s.x',), {'a': 1})
    c = Candidate(
        'theme',
        's',
        FIRST.date(),
        LAST.date(),
        2,
        entity_key=SNOW,
        scope=Scope('person', person_key=8),
    )
    assert asyncio.run(shots.pool_keys(fake_session(SimpleNamespace()), PROJECT, c, e)) == [4, 5]
    assert (seen['meaning'], seen['person_key'], seen['place'], seen['where']) == (
        SNOW,
        8,
        None,
        ('s.x',),
    )


@pytest.mark.parametrize(
    ('country', 'admin1', 'geonames', 'key'),
    [
        ('PT', '14', 2267057, 'locality:2267057'),
        ('PT', '14', None, 'admin1:PT.14'),
        ('CH', None, None, 'country:CH'),
    ],
)
def test_a_place_group_is_the_finest_place_the_photo_has(
    country: str, admin1: str | None, geonames: int | None, key: str
) -> None:
    assert theme_reads.place_of(country, admin1, geonames) == key
    test, binds = theme_reads._place_condition(key)
    assert test.count(':') == len(binds)  # every placeholder of the test is bound
    assert ('geonames_id IS NULL' in test) == (geonames is None)


def _event_view(
    monkeypatch: pytest.MonkeyPatch, *rows: tuple[str, float, float]
) -> builder.MeaningView:
    """The meaning view of an event that matches the given ``(event kind, score, share)`` meanings."""
    loaded = LoadedSet(
        MeaningSetBody.model_construct(
            meanings=[entry(name, kind='event_kind', title_family=name) for name, _s, _h in rows]
        ),
        3,
    )

    async def of_events(_s: Any, keys: Any) -> dict[int, list[meaning_reads.EventMeaningRow]]:
        return {
            keys[0]: [
                meaning_reads.EventMeaningRow(
                    keys[0], 90 + i, 'id', name, 'event_kind', score, share
                )
                for i, (name, score, share) in enumerate(rows)
            ]
        }

    monkeypatch.setattr(builder.meaning_reads, 'meanings_of_events', of_events)
    c = Candidate('event', 'event:5', FIRST.date(), FIRST.date(), 40, entity_key=5)
    return asyncio.run(
        builder._meaning_view(fake_session(SimpleNamespace()), loaded, c, 'en', ThemeEvidence())
    )


def test_a_weak_event_kind_does_not_name_a_scenic_drive_camping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = _event_view(monkeypatch, ('camping', 0.152, 0.611))
    assert (view.event_kind, view.event_words, view.moods) == (None, (), ())


def test_a_supported_event_kind_names_the_event(monkeypatch: pytest.MonkeyPatch) -> None:
    view = _event_view(monkeypatch, ('sightseeing', 0.245, 0.877))
    assert view.event_kind == 'sightseeing'
    assert view.event_words == ('Sightseeing',)


def test_two_close_event_kinds_name_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    view = _event_view(monkeypatch, ('dinner', 0.250, 0.9), ('party', 0.248, 0.9))
    assert view.event_kind is None
