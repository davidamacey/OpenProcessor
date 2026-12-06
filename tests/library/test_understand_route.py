"""The understood sentence (``GET {L}/search/understand``): the route's service over a real library.

The eight-photo library of the exclusion tests (June 2019, the people Ana and Bo). Database tests,
pending the wave run; the two that need no database (the limits of the query, the routing) run offline.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import threading
from typing import Any

import pytest
from _exclusion_worlds import _listed, _sql, create_person_rule
from _memories_world import bound
from _route_helpers import api_routes
from pydantic import ValidationError

from src.db.session import async_session_factory
from src.domain import query_sentence as qs
from src.main import app
from src.schemas.curation.library_organise import LibraryFilter
from src.schemas.curation.library_understand import UnderstandQuery, Understood
from src.services.library import understand


@pytest.fixture(autouse=True)
def _own_date_rules_offline(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """The offline tests run the own date rules only (``dateparser`` is in the API image, not in
    the offline environment); the database tests of the wave run the real one."""
    if request.node.get_closest_marker('db') is None:
        monkeypatch.setattr(qs, 'dateparser_dates', lambda _text, _ctx: [])


async def ask(world: dict[str, Any], sentence: str, **kw: Any) -> Understood:
    async with bound(world), async_session_factory()() as session:
        return await understand.understand(
            session, world['project'], UnderstandQuery(q=sentence, **kw)
        )


def kinds(answer: Understood) -> list[str]:
    return [c.kind for c in answer.chips]


# --- offline ----------------------------------------------------------------------------------------


def test_a_sentence_of_501_characters_is_refused_and_500_is_not() -> None:
    UnderstandQuery(q='a' * 500)
    with pytest.raises(ValidationError):
        UnderstandQuery(q='a' * 501)
    with pytest.raises(ValidationError):
        UnderstandQuery(q='')
    with pytest.raises(ValidationError):
        UnderstandQuery(q='x', drop=['chip'] * 21)


def test_the_understand_route_is_its_own_handler_beside_the_search() -> None:
    by_path = {r.path: r.endpoint.__name__ for r in api_routes(app) if 'GET' in r.methods}
    base = '/curation/projects/{project}/library/search'
    assert by_path[f'{base}/understand'] == 'get_library_understand'
    assert by_path[base] == 'get_library_search'
    assert by_path[f'{base}/suggest'] == 'get_search_suggest'


# --- offline: the answer as the route serves it -----------------------------------------------------

TODAY = dt.date(2026, 7, 15)


def _read(kind: str, value: str, label: str, photos: int = 0, **terms: Any) -> qs.Reading:
    return qs.Reading(kind, value, label, photos, terms)


def _answer(
    sentence: str,
    *,
    drop: tuple[str, ...] = (),
    pick: tuple[str, ...] = (),
    apply: tuple[str, ...] = (),
) -> Understood:
    names = {
        'person': {'anna': [_read('person', 'p-anna', 'Anna', person=['p-anna'])]},
        'place': {
            'paris': [_read('place', 'locality:1', 'Paris', 10, place=['locality:1'])],
            'italy': [_read('place', 'country:IT', 'Italy', place=['country:IT'])],
        },
        'keyword': {
            'pizza': [_read('keyword', 'pizza', 'pizza', 9, keyword=['pizza'])],
        },
        'class': {
            'cat': [_read('class', 'cat', 'cat', class_name=['cat'])],
            'dog': [_read('class', 'dog', 'dog', class_name=['dog'])],
        },
    }
    names['person']['paris'] = [_read('person', 'p-paris', 'Paris', 500, person=['p-paris'])]
    ctx = qs.Context(TODAY, qs.load_words('en'), first_year=1998)
    parsed = qs.parse(sentence, qs.Vocabulary(names), ctx, drop=drop, pick=pick, apply=apply)
    return understand._answer(sentence, parsed, WORDS_EN, ctx.words, dropped=bool(drop))


WORDS_EN = understand._served('en')


def test_the_chips_are_served_in_words_with_the_merged_filter() -> None:
    answer = _answer('Anna in Italy last summer')
    assert [(c.kind, c.label, c.typed) for c in answer.chips] == [
        ('person', 'Anna', 'Anna'),
        ('place', 'Italy', 'in Italy'),
        ('date', 'Jun to Aug 2025', 'last summer'),
    ]
    assert answer.filter == LibraryFilter(
        person=['p-anna'], place=['country:IT'], taken_from='2025-06-01', taken_to='2025-08-31'
    )
    assert (answer.words, answer.query, answer.unsure, answer.note) == (None, None, False, None)


def test_the_answer_names_the_language_the_sentence_was_read_in() -> None:
    assert _answer('pizza in Italy').language == 'en'
    parsed = qs.parse('la playa', qs.Vocabulary({}), qs.Context(TODAY, qs.load_words('es')))
    spanish = understand._answer('la playa', parsed, WORDS_EN, qs.load_words('es'), dropped=False)
    assert spanish.language == 'es'


def test_a_class_and_a_keyword_are_offered_and_the_sentence_is_searched_with_them() -> None:
    answer = _answer('cats on the beach')
    (chip,) = answer.chips
    assert (chip.kind, chip.applied) == ('class', False)
    assert answer.filter == LibraryFilter()
    assert answer.query == 'cats on the beach'
    assert answer.words == 'beach'  # the parse's leftover is unchanged
    pizza = _answer('pizza in Italy')
    assert [(c.kind, c.applied) for c in pizza.chips] == [('keyword', False), ('place', True)]
    assert pizza.filter == LibraryFilter(place=['country:IT'])
    assert pizza.query == 'pizza'


def test_applying_an_offered_chip_makes_it_a_filter_and_takes_its_words_out_of_the_query() -> None:
    answer = _answer('cats on the beach', apply=('class:cat',))
    assert [c.applied for c in answer.chips] == [True]
    assert answer.filter == LibraryFilter(class_name=['cat'])
    assert answer.query == 'on the beach'
    # an id the sentence does not offer is ignored, as for `pick` and `drop`
    assert _answer('cats on the beach', apply=('class:dog', 'place:country:IT')) == _answer(
        'cats on the beach'
    )


def test_person_place_and_date_words_leave_the_query_and_the_little_words_stay() -> None:
    answer = _answer('Anna with a cat at the beach in Italy last summer')
    assert answer.query == 'with a cat at the beach'
    assert answer.filter.person == ['p-anna']
    assert _answer('Anna in Italy').query is None


def test_a_chip_with_two_readings_names_the_other_in_words() -> None:
    (chip,) = _answer('Paris').chips
    assert chip.chip_id == 'person:p-paris'
    assert [(a.chip_id, a.label) for a in chip.alternatives] == [
        ('place:locality:1', 'Paris (place)')
    ]
    (picked,) = _answer('Paris', pick=('place:locality:1',)).chips
    assert picked.filter == LibraryFilter(place=['locality:1'])


def test_a_rule_chip_is_one_chip_with_its_rule_and_a_label_naming_its_parts() -> None:
    answer = _answer('cats or dogs')
    (chip,) = answer.chips
    assert chip.kind == 'rule'
    assert chip.label == 'Advanced rule: cat or dog'
    assert (chip.applied, answer.filter) == (False, LibraryFilter())
    assert chip.filter.rule is not None
    assert _answer('cats or dogs', apply=(chip.chip_id,)).filter.rule == chip.filter.rule


def test_nothing_matched_is_the_sentence_as_typed_with_the_served_note() -> None:
    answer = _answer('  a "red door" in the dusk  ')
    assert answer.chips == []
    assert (answer.unsure, answer.words) == (True, 'a "red door" in the dusk')
    assert answer.query == 'a "red door" in the dusk'
    assert answer.note == WORDS_EN['unsure_note']
    assert answer.filter == LibraryFilter()


def test_nothing_matched_drops_the_little_words_and_keeps_the_rest_as_typed() -> None:
    # the live sets: "dancing at Mollerhof" and "a red kettle on the table" are searched without
    # "at", "a", "on", "the", as they are when a chip was found
    assert _answer('dancing at Mollerhof').words == 'dancing Mollerhof'
    assert _answer('a red kettle on the table').words == 'red kettle table'
    assert _answer('dancing at Mollerhof').unsure is True
    # the syntax of the search (a phrase in quotes) is the person's, and the sentence of little words
    # alone is never emptied
    assert _answer('a "red door" in the dusk').words == 'a "red door" in the dusk'
    assert _answer('in the').words == 'in the'


def test_taking_every_chip_out_is_not_unsure() -> None:
    answer = _answer('Anna in Italy', drop=('person:p-anna', 'place:country:IT'))
    assert (answer.chips, answer.words, answer.unsure, answer.note) == (
        [],
        'Anna Italy',
        False,
        None,
    )
    assert _answer('Anna in Italy', drop=('person:p-anna', 'place:country:IT')).query == (
        'Anna in Italy'
    )


# --- database ---------------------------------------------------------------------------------------


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_person_a_date_and_the_words_left(world: dict[str, Any]) -> None:
    _listed(world)
    answer = await ask(world, 'Ana at the beach June 2019')
    assert kinds(answer) == ['person', 'date']
    assert answer.words == 'beach'
    assert answer.unsure is False
    # the photos of a sentence are those of the same filter typed by hand
    assert answer.filter == LibraryFilter(
        person=[world['ana']], taken_from='2019-06-01', taken_to='2019-06-30'
    )


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.parametrize('typed', ['Søren', 'soren', 'SØREN at the beach'])
async def test_a_person_named_with_a_stroked_letter_is_a_chip_typed_either_way(
    world: dict[str, Any], typed: str
) -> None:
    """``unaccent`` maps o-with-stroke to o; the parser's own NFKD fold does not (audit F2)."""
    _sql(
        world['pg'],
        "UPDATE entity_state SET name = 'Søren' WHERE entity_key = "
        '(SELECT entity_key FROM entities WHERE entity_id = %s::uuid)',
        world['ana'],
    )
    _listed(world)
    answer = await ask(world, typed)
    assert kinds(answer) == ['person']
    assert answer.filter == LibraryFilter(person=[world['ana']])


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_person_under_a_hide_rule_is_never_a_chip_and_the_word_stays(
    world: dict[str, Any],
) -> None:
    _listed(world)
    assert kinds(await ask(world, 'Ana at the beach')) == ['person']
    await create_person_rule(world, 'hide')
    answer = await ask(world, 'Ana at the beach')
    assert answer.chips == []
    assert answer.unsure is True
    assert answer.words == 'Ana beach'
    assert answer.filter == LibraryFilter()


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_place_the_library_does_not_hold_is_not_a_chip(world: dict[str, Any]) -> None:
    _listed(world)
    answer = await ask(world, 'Ana in Italy')
    assert kinds(answer) == ['person']
    assert answer.words == 'Italy'


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_dropped_chips_words_are_in_the_words(world: dict[str, Any]) -> None:
    _listed(world)
    answer = await ask(world, 'Ana June 2019', drop=[f'person:{world["ana"]}'])
    assert kinds(answer) == ['date']
    assert answer.words == 'Ana'
    assert answer.unsure is False


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_camera_whose_photos_are_all_trashed_is_not_a_chip(world: dict[str, Any]) -> None:
    pg, keys = world['pg'], world['keys']
    _sql(
        pg,
        "UPDATE photo_capture SET camera_make = 'FUJIFILM', camera_model = 'X-T3' "
        'WHERE photo_key = ANY(%s)',
        keys[:2],
    )
    _sql(
        pg,
        "UPDATE photo_capture SET camera_make = 'Apple', camera_model = 'iPhone 12' "
        'WHERE photo_key = %s',
        keys[2],
    )
    seen = await ask(world, 'my Fuji')
    assert [c.chip_id for c in seen.chips] == ['camera-make:fujifilm']
    assert seen.filter.camera_model == ['X-T3']
    _sql(pg, 'UPDATE photo_state SET trashed_at = now() WHERE photo_key = ANY(%s)', keys[:2])
    gone = await ask(world, 'my Fuji')
    assert gone.chips == []
    assert gone.words == 'Fuji'
    assert [c.chip_id for c in (await ask(world, 'my iPhone')).chips] == ['camera:iphone']


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_parse_runs_off_the_event_loop(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A date step that blocks holds a worker thread, not the loop: a second request is served."""
    entered, release, calls = threading.Event(), threading.Event(), []

    def slow(_text: str, _ctx: qs.Context) -> list[Any]:
        calls.append(1)
        if len(calls) == 1:
            entered.set()
            assert release.wait(20)
        return []

    monkeypatch.setattr(qs, 'dateparser_dates', slow)
    first = asyncio.create_task(ask(world, 'Ana last year'))
    try:
        assert await asyncio.to_thread(entered.wait, 20)
        second = await asyncio.wait_for(ask(world, 'Bo'), 20)
        assert not first.done()
        assert second.sentence == 'Bo'
    finally:
        release.set()
    assert (await asyncio.wait_for(first, 20)).sentence == 'Ana last year'
