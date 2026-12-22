"""The memory title table: our own rows, filled from facts, never an empty title (INTERFACE section 13)."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any, get_args

import pytest

from src.domain.memory_titles import (
    ANY_EVENT_KIND,
    PLACE_FIELDS,
    PLAIN,
    TABLE_DIR,
    VARIANTS,
    TitleTableError,
    choose_variant,
    day_line,
    fill_title,
    join_list,
    load_templates,
    plural,
    why_line,
    without_place,
    years_line,
)
from src.schemas.curation.library_create import MemoryKind
from src.services.library.settings import TITLE_LANGUAGES


EN = load_templates('en')
ALWAYS: dict[str, Any] = {
    'day': 6,
    'month': 5,
    'year': 2024,
    'n': 5,
    'days': 9,
    'words': 'Our hikes',
}

# The 17 example rows of the plan: (kind, event kind, variant, facts, the title it fills to).
EXAMPLES: list[tuple[str, str | None, str, dict[str, Any], str]] = [
    ('event', 'hiking', 'plain', {}, 'Up the trail'),
    ('event', 'hiking', 'place', {'place': 'Grasmere'}, 'Trails above Grasmere'),
    ('event', 'beach_day', 'person', {'person': 'Ana'}, 'Salt air with Ana'),
    (
        'event',
        'beach_day',
        'group',
        {'people': ['Ana', 'Ben', 'Kai']},
        'Ana, Ben and Kai by the water',
    ),
    ('event', 'winter_sport', 'plain', {}, 'Cold air, fresh snow'),
    ('event', 'dinner', 'person', {'person': 'Ben'}, 'Around the table with Ben'),
    ('event', 'concert', 'place', {'place': 'Leeds'}, 'Live sound in Leeds'),
    ('birthday', None, 'person', {'person': 'Kai'}, 'Candles for Kai'),
    ('event', None, 'place', {'place': 'Porto', 'month': 5, 'year': 2024}, 'Porto, May 2024'),
    ('event', None, 'plain', {'day': 6, 'month': 4, 'year': 2021}, 'April 6, 2021'),
    ('event', None, 'two_places', {'place_a': 'Kyoto', 'place_b': 'Nara'}, 'Kyoto and Nara'),
    ('trip', None, 'route', {'place_a': 'Lyon', 'place_b': 'Nice'}, 'From Lyon to Nice'),
    ('trip', None, 'region', {'days': 9, 'region': 'Sicily'}, '9 days around Sicily'),
    ('event', None, 'home', {'month': 3}, 'Close to home, March'),
    ('on_this_day', None, 'plain', {'n': 5}, '5 years ago this week'),
    ('person', None, 'person', {'person': 'Ana'}, 'Ana, year by year'),
    (
        'theme',
        'snow',
        'person',
        {'person': 'Ben'},
        'Ben and the snow, over the years',
    ),
    ('period', None, 'year', {'year': 2023}, '2023, looking back'),
    ('rediscover', None, 'plain', {}, 'Worth another look'),
    (
        'rediscover',
        None,
        'year',
        {'first_year': 2018, 'last_year': 2020},
        'Worth another look, 2018 to 2020',
    ),
    ('rediscover', None, 'person', {'person': 'Ana'}, 'Ana, from years ago'),
    ('tradition', None, 'plain', {}, 'Year after year'),
    ('tradition', None, 'group', {'people': ['Ana', 'Ben']}, 'Ana and Ben, year after year'),
    ('birthday', '@birthday', 'age', {'person': 'Ana', 'age': 8}, 'Ana turns 8'),
]


@pytest.mark.parametrize(('kind', 'event_kind', 'variant', 'facts', 'title'), EXAMPLES)
def test_the_example_rows_fill_to_their_examples(
    kind: str, event_kind: str | None, variant: str, facts: dict[str, Any], title: str
) -> None:
    assert fill_title(kind, event_kind, variant, {**ALWAYS, **facts}, EN, 'en') == title


def test_the_month_row_of_a_period_names_the_month() -> None:
    facts = {'month': 6, 'year': 2023}
    assert fill_title('period', None, 'month', facts, EN, 'en') == 'All of June 2023'


def test_a_missing_placeholder_falls_to_the_plain_row_never_to_an_empty_title() -> None:
    assert fill_title('event', 'hiking', 'place', ALWAYS, EN, 'en') == 'Up the trail'
    assert fill_title('event', 'dinner', 'person', ALWAYS, EN, 'en') == 'Around the table'
    assert fill_title('event', 'unknown_kind', 'place', ALWAYS, EN, 'en') == 'May 6, 2024'
    assert (
        fill_title('trip', None, 'region', {'month': 5, 'year': 2024}, EN, 'en') == 'Trip, May 2024'
    )


def test_an_empty_or_blank_fact_counts_as_missing() -> None:
    facts = {**ALWAYS, 'person': '  ', 'people': []}
    assert fill_title('event', 'dinner', 'person', facts, EN, 'en') == 'Around the table'


def test_every_memory_kind_has_a_plain_row_that_fills_from_the_always_given_facts() -> None:
    for kind, by_event in EN['rows'].items():
        assert PLAIN in by_event[ANY_EVENT_KIND], kind
        assert fill_title(kind, None, PLAIN, ALWAYS, EN, 'en')


def test_every_event_kind_row_set_has_a_plain_row_and_known_variants() -> None:
    for by_event in EN['rows'].values():
        for event_kind, variants in by_event.items():
            assert PLAIN in variants, event_kind
            assert set(variants) <= set(VARIANTS), event_kind


def test_no_row_leaves_a_placeholder_unfilled_when_every_fact_is_given() -> None:
    every = {
        **ALWAYS,
        'place': 'P',
        'place_a': 'A',
        'place_b': 'B',
        'person': 'X',
        'people': ['X', 'Y'],
        'region': 'R',
        'event': 'E',
        'age': 8,
        'first_year': 2018,
        'last_year': 2020,
    }
    for kind, by_event in EN['rows'].items():
        for event_kind, variants in by_event.items():
            for variant in variants:
                title = fill_title(kind, event_kind, variant, every, EN, 'en')
                assert not re.search(r'[{}]', title), (kind, event_kind, variant)


MEANING_SET = Path(__file__).resolve().parents[2] / 'examples' / 'meanings' / 'default.json'


def test_every_title_family_of_the_shipped_meaning_set_has_event_rows_in_every_variant() -> None:
    """An event-kind meaning is titled by an ``event`` row, a theme meaning by a ``theme`` row."""
    meanings = json.loads(MEANING_SET.read_text(encoding='utf-8'))['meanings']
    families = {(m['kind'], m['title_family']) for m in meanings if m.get('title_family')}
    assert {kind for kind, _family in families} == {'event_kind', 'theme'}
    for kind, family in sorted(families):
        variants = EN['rows']['theme' if kind == 'theme' else 'event'].get(family)
        assert variants is not None, f'no {kind} row for the title family {family!r}'
        assert {'plain', 'place', 'person', 'group'} <= set(variants), family


def test_a_named_holiday_and_a_named_birthday_have_rows_that_say_the_name() -> None:
    held = {**ALWAYS, 'event': 'Christmas Day', 'person': 'Ana', 'place': 'Porto'}
    assert fill_title('holiday', '@holiday', 'plain', held, EN, 'en') == 'Christmas Day, 2024'
    assert fill_title('holiday', '@holiday', 'place', held, EN, 'en') == 'Christmas Day in Porto'
    assert fill_title('birthday', '@birthday', 'plain', held, EN, 'en') == "Ana's birthday"
    # a holiday with no name given falls to the table's own row, never to an empty title
    assert fill_title('holiday', '@holiday', 'plain', ALWAYS, EN, 'en') == 'Holiday memories, 2024'


def test_a_birthday_without_an_age_falls_to_its_plain_row() -> None:
    assert fill_title('birthday', '@birthday', 'age', {**ALWAYS, 'person': 'Ana'}, EN, 'en') == (
        "Ana's birthday"
    )


def test_a_meaning_name_can_never_be_the_key_of_a_named_source_row() -> None:
    pattern = re.compile(r'^[a-z][a-z0-9_]{1,39}$')
    for kind in ('holiday', 'birthday'):
        named = [k for k in EN['rows'][kind] if k.startswith('@')]
        assert named
        assert not any(pattern.match(k) for k in named)


def test_a_kind_without_rows_and_another_language_are_refused() -> None:
    with pytest.raises(TitleTableError, match='no rows'):
        fill_title('nothing', None, PLAIN, ALWAYS, EN, 'en')
    with pytest.raises(TitleTableError, match='not'):
        fill_title('event', None, PLAIN, ALWAYS, EN, 'de')
    with pytest.raises(TitleTableError, match='no memory title file'):
        load_templates('xx')


def test_lists_join_the_way_the_table_says() -> None:
    assert join_list(['A'], EN) == 'A'
    assert join_list(['A', 'B'], EN) == 'A and B'
    assert join_list(['A', 'B', 'C'], EN) == 'A, B and C'
    assert join_list(['A', 'B', 'C', 'D', 'E'], EN) == 'A, B and 3 more'


def test_plural_forms() -> None:
    assert plural(1, 'year', EN) == '1 year'
    assert plural(5, 'year', EN) == '5 years'
    assert plural(2346, 'day', EN) == '2,346 days'
    assert fill_title('on_this_day', None, PLAIN, {**ALWAYS, 'n': 1}, EN, 'en') == (
        '1 year ago this week'
    )


@pytest.mark.parametrize(
    ('shares', 'place', 'variant'),
    [
        ({'Ana': 0.6}, 'Porto', 'person'),
        ({'Ana': 0.5, 'Ben': 0.1}, None, 'person'),
        ({'Ana': 0.4}, 'Porto', 'place'),
        ({'Ana': 0.4}, None, 'plain'),
        ({'Ana': 0.35, 'Ben': 0.3}, 'Porto', 'group'),
        ({'Ana': 0.6, 'Ben': 0.35, 'Kai': 0.3}, None, 'group'),
        ({'A': 0.3, 'B': 0.3, 'C': 0.3, 'D': 0.3}, 'Porto', 'place'),
        ({}, None, 'plain'),
    ],
)
def test_the_variant_rule(shares: dict[str, float], place: str | None, variant: str) -> None:
    assert choose_variant(shares, place) == variant


def test_every_shipped_language_has_a_file_with_the_keys_of_english() -> None:
    def shape(table: dict[str, Any]) -> dict[str, Any]:
        return {
            'top': sorted(table),
            'months': len(table['months']),
            'list': sorted(table['list']),
            'plurals': sorted(table['plurals']),
            'rows': {k: sorted(v) for k, v in table['rows'].items()},
            'facts': sorted(table['facts']),
        }

    assert 'en' in TITLE_LANGUAGES
    assert {p.stem for p in TABLE_DIR.glob('*.json')} == set(TITLE_LANGUAGES)
    for code in TITLE_LANGUAGES:
        assert shape(load_templates(code)) == shape(EN)
        assert load_templates(code)['language'] == code


def test_a_prompt_memory_is_titled_with_the_persons_own_words() -> None:
    facts = {**ALWAYS, 'words': 'Our hikes in autumn'}
    assert fill_title('prompt', None, PLAIN, facts, EN, 'en') == 'Our hikes in autumn'


def test_the_years_of_a_memory_are_listed_or_given_as_a_range() -> None:
    assert years_line([2020], EN) == 'Photos from 2020'
    assert years_line([2020, 2022], EN) == 'Photos from 2020 and 2022'
    assert years_line([2018, 2019, 2021, 2024], EN) == 'Photos from 2018 to 2024'


def test_every_memory_kind_says_what_it_is_made_from() -> None:
    for kind in get_args(MemoryKind):
        assert why_line(kind, EN).endswith('.'), kind


def test_a_day_is_written_in_the_tables_own_date_style() -> None:
    assert day_line(dt.date(2020, 12, 13), EN) == 'December 13, 2020'


def test_the_graph_kinds_are_titled_by_the_group_and_by_the_last_time_with_a_person() -> None:
    names = ['Ana', 'Ben', 'Kai', 'Lia', 'Max']
    assert fill_title('group', None, 'group', {**ALWAYS, 'people': names}, EN, 'en') == (
        'Ana, Ben and 3 more, over the years'
    )
    assert fill_title('group', None, 'plain', ALWAYS, EN, 'en') == 'Together, 2024'
    assert fill_title('last_seen', None, 'person', {**ALWAYS, 'person': 'Ana'}, EN, 'en') == (
        'The last time with Ana'
    )


def test_a_group_with_no_named_member_falls_to_the_plain_title_never_to_a_guess() -> None:
    assert fill_title('group', None, 'group', {**ALWAYS, 'people': []}, EN, 'en') == (
        'Together, 2024'
    )


def test_a_reunion_and_a_first_visit_are_titled_by_their_fact_and_no_other_event_is() -> None:
    assert {'reunion', 'reunion_people', 'first_place'} <= set(VARIANTS)
    ana = {**ALWAYS, 'people': ['Ana', 'Ben']}
    assert (
        fill_title('event', None, 'reunion_people', ana, EN, 'en')
        == 'Together again with Ana and Ben'
    )
    assert fill_title('event', None, 'reunion', ALWAYS, EN, 'en') == 'Together again'
    place = {**ALWAYS, 'place': 'Porto'}
    assert fill_title('event', None, 'first_place', place, EN, 'en') == 'First time in Porto'
    # a missing name or place falls to the plain date title, never to a guess
    assert fill_title('event', None, 'first_place', ALWAYS, EN, 'en') == 'May 6, 2024'
    assert fill_title('event', None, 'reunion_people', ALWAYS, EN, 'en') == 'May 6, 2024'
    # an ordinary event with a named person is not a reunion
    assert 'Together' not in fill_title(
        'event', None, 'person', {**ALWAYS, 'person': 'Ana'}, EN, 'en'
    )


_FACTS = {
    'place': 'Zedville',
    'place_a': 'Zedville',
    'place_b': 'Yedville',
    'region': 'Zedshire',
    'event': 'Easter',
    'person': 'Ana',
    'people': ['Ana', 'Bo'],
    'words': 'the beach',
    'days': 3,
    'n': 2,
    'month': 6,
    'year': 2026,
    'day': 13,
    'first_year': 2019,
    'last_year': 2024,
    'age': 7,
}


@pytest.mark.parametrize(
    ('kind', 'event_kind', 'variant'),
    [
        (kind, event_kind, variant)
        for kind, families in load_templates('en')['rows'].items()
        for event_kind, rows in families.items()
        for variant in rows
    ],
)
def test_a_title_of_every_row_names_no_place_afterwards(
    kind: str, event_kind: str, variant: str
) -> None:
    table = load_templates('en')
    title = fill_title(kind, event_kind, variant, _FACTS, table, 'en')
    had_place = any(
        f'{{{name}}}' in table['rows'][kind][event_kind][variant] for name in PLACE_FIELDS
    )
    got = without_place(kind, title, dt.date(2026, 6, 13), table)
    if had_place:
        assert got is not None
        assert not {'Zedville', 'Yedville', 'Zedshire'} & set(re.split(r'\W+', got))
    else:
        assert got is None, 'a title with no place is left as it is'


@pytest.mark.parametrize(
    ('kind', 'title', 'expected'),
    [
        ('trip', 'Trip to Sintra, Portugal, June 2026', 'Trip, June 2026'),
        ('event', 'Sintra, Portugal, June 2026', 'June 13, 2026'),
        ('event', 'Dinner in Sintra, Portugal', 'Around the table'),
        ('holiday', 'Christmas in Sintra', 'Christmas, 2026'),
        ('birthday', "Ana's birthday in Sintra", "Ana's birthday"),
        ('event', 'Ana and Bo on the trail', None),
        ('event', 'Our own words', None),
    ],
)
def test_a_stored_title_loses_its_place_and_nothing_else(
    kind: str, title: str, expected: str | None
) -> None:
    assert without_place(kind, title, dt.date(2026, 6, 13), load_templates('en')) == expected
