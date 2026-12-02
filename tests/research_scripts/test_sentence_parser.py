"""Sentence parser of run RQ1 (scripts/research/sentence_parser): every expected value is worked out beside it."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest

from scripts.research.sentence_parser import parse as sp


def vocab(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        'library_day': '2026-07-15',  # a Wednesday
        'home_latitude': 47.4,
        'library_first_year': 1998,
        'little_words': [
            'in',
            'at',
            'on',
            'of',
            'with',
            'from',
            'during',
            'the',
            'a',
            'an',
            'my',
            'our',
            'photos',
            'photo',
            'pictures',
            'and',
        ],
        'people': [
            {'id': 'P1', 'name': 'Anna', 'photos': 100},
            {'id': 'P2', 'name': 'Ben', 'photos': 50},
            {'id': 'P3', 'name': 'Paris', 'photos': 500},
            {'id': 'P4', 'name': 'Tina Fey', 'photos': 20},
        ],
        'places': [
            {'key': 'country:IT', 'kind': 'country', 'name': 'Italy', 'photos': 900},
            {'key': 'country:FR', 'kind': 'country', 'name': 'France', 'photos': 800},
            {'key': 'locality:1', 'kind': 'locality', 'name': 'Paris', 'photos': 10},
            {'key': 'locality:2', 'kind': 'locality', 'name': 'Zürich', 'photos': 10},
        ],
        'cameras': [
            {'make': 'FUJIFILM', 'model': 'X-T3'},
            {'make': 'Apple', 'model': 'iPhone 14 Pro'},
            {'make': 'Apple', 'model': 'iPhone 12'},
            {'make': 'Canon', 'model': 'Canon EOS R5'},
            {'make': 'motorola', 'model': 'motorola one macro'},
        ],
        'make_forms': {'fuji': 'fujifilm', 'canon': 'canon', 'apple': 'apple'},
        'albums': [{'id': 'A1', 'title': 'Summer in Rome'}, {'id': 'A2', 'title': 'Best of 2019'}],
        'keywords': [{'name': 'pizza', 'photos': 5}, {'name': 'garden', 'photos': 5}],
        'classes': ['cat', 'dog', 'person', 'pizza'],
        'meanings': [
            {'name': 'beach_day', 'label': 'Beach day', 'phrases': ['a sunny day at the seaside']},
            {'name': 'snow', 'label': 'Snow', 'phrases': []},
        ],
    }
    return base | over


@pytest.fixture(scope='module')
def ix() -> sp.Index:
    return sp.build_index(vocab())


def chips(result: dict[str, Any]) -> list[tuple[str, Any]]:
    return [(c['kind'], c['value']) for c in result['chips']]


# ------------------------------------------------------------------ tokens and runs


def test_tokens_fold_case_accents_and_possessive():
    assert sp.tokens("Zürich's Café-Bar, 5 June") == ['zurich', 'cafe', 'bar', '5', 'june']


def test_candidates_longest_first_and_capped():
    runs = sp.candidates(['a', 'b', 'c', 'd', 'e'])
    assert runs[0] == (0, 4)
    assert runs[1] == (1, 5)
    assert runs[-1] == (4, 5)
    assert len(runs) == 2 + 3 + 4 + 5
    assert len(sp.candidates(['w'] * 200)) == 4 * 60 - (3 + 2 + 1)  # the first 60 words only


# ------------------------------------------------------------------ the card's rows


def test_pizza_in_italy_2019(ix):
    r = sp.parse('pizza in Italy 2019', ix)
    assert chips(r) == [
        ('keyword', 'pizza'),  # keyword outranks class when two kinds share the run
        ('place', 'country:IT'),
        ('date', '2019-01-01..2019-12-31'),
    ]
    assert r['words'] == []  # "in" is a little word and goes with its chip


def test_anna_at_the_beach_last_summer_north(ix):
    r = sp.parse('Anna at the beach last summer', ix)
    assert chips(r) == [('person', 'P1'), ('date', '2025-06-01..2025-08-31')]
    assert r['words'] == ['beach']  # beach alone is no meaning name, label or phrase: a word


def test_last_summer_south_is_december_to_february():
    south = sp.build_index(vocab(home_latitude=-33.9))
    r = sp.parse('Anna at the beach last summer', south)
    assert ('date', '2025-12-01..2026-02-28') in chips(r)


def test_paris_person_and_town_one_chip_with_alternative_more_photos_first(ix):
    r = sp.parse('Paris', ix, order='photos')
    assert chips(r) == [('person', 'P3')]  # 500 photos against the town's 10
    chip = sp._claims(['paris'], ix, [], 'photos')[0]
    assert [a.kind for a in chip.alternatives] == ['place']
    swapped = sp.build_index(
        vocab(
            people=[{'id': 'P3', 'name': 'Paris', 'photos': 5}],
            places=[{'key': 'locality:1', 'kind': 'locality', 'name': 'Paris', 'photos': 900}],
        )
    )
    assert chips(sp.parse('Paris', swapped, order='photos')) == [('place', 'locality:1')]


def test_word_in_no_vocabulary_is_in_the_words(ix):
    r = sp.parse('Anna eating gnocchi on the quay', ix)
    assert chips(r) == [('person', 'P1')]
    assert r['words'] == ['eating', 'gnocchi', 'quay']


def test_every_word_is_in_a_chip_or_in_the_words(ix):
    r = sp.parse('photos of Anna and zebra stripes in Italy last year with my Fuji', ix)
    assert [k for k, _ in chips(r)] == ['person', 'place', 'date', 'camera_make']
    assert r['words'] == ['zebra', 'stripes']  # every other non-little word is inside a chip


def test_dropping_a_chip_returns_its_words(ix):
    # a dropped chip is parsed again without the vocabulary kind that made it
    no_italy = sp.build_index(vocab(places=[]))
    r = sp.parse('pizza in Italy 2019', no_italy)
    assert r['words'] == ['italy']
    assert ('date', '2019-01-01..2019-12-31') in chips(r)


def test_my_fuji_is_a_make_chip_and_iphone_a_model_chip(ix):
    assert chips(sp.parse('my Fuji', ix)) == [('camera_make', 'fujifilm')]
    assert chips(sp.parse('my iPhone', ix)) == [('camera_model', 'iphone')]
    assert chips(sp.parse('iPhone 14', ix)) == [('camera_model', 'iphone 14')]
    assert chips(sp.parse('EOS R5', ix)) == [('camera_model', 'eos r5')]  # the make word left off


def test_loose_camera_words_are_not_cameras(ix):
    r = sp.parse('one pro mark', ix)
    assert r['chips'] == []
    assert r['words'] == ['one', 'pro', 'mark']


def test_or_between_places_people_and_things(ix):
    assert chips(sp.parse('Italy or France', ix)) == [
        ('place', 'country:IT'),
        ('place', 'country:FR'),
    ]
    assert sp.parse('Italy or France', ix)['words'] == []
    assert chips(sp.parse('Anna or Ben', ix)) == [('person_any', ['P1', 'P2'])]
    r = sp.parse('cats or dogs', ix)
    assert chips(r) == [('rule', {'match': 'any', 'parts': [['class', 'cat'], ['class', 'dog']]})]
    assert r['words'] == []


def test_not_and_without_make_a_none_rule(ix):
    r = sp.parse('Italy without Anna', ix)
    assert chips(r) == [
        ('place', 'country:IT'),
        ('rule', {'match': 'none', 'parts': [['person', 'P1']]}),
    ]
    assert r['words'] == []
    assert sp.parse('not dogs', ix)['chips'][0]['value']['match'] == 'none'
    assert sp.parse('without crowds', ix)['words'] == ['without', 'crowds']


def test_album_beats_the_season_and_the_year_inside_it(ix):
    r = sp.parse('Best of 2019 and summer in rome', ix)
    assert chips(r) == [('album', 'A2')]  # one album chip only; the second is its alternative
    assert r['words'] == []


def test_second_date_is_an_alternative_not_a_chip(ix):
    r = sp.parse('2019 or 2020', ix)
    assert chips(r) == [('date', '2019-01-01..2019-12-31')]


def test_plural_class_and_meaning(ix):
    assert chips(sp.parse('dogs', ix)) == [('class', 'dog')]
    r = sp.parse('beach day', ix)
    assert chips(r) == [('meaning', 'beach_day')]
    assert r['words'] == [
        'beach',
        'day',
    ]


# ------------------------------------------------------------------ dates


@pytest.mark.parametrize(
    ('text', 'want'),
    [
        ('2019', '2019-01-01..2019-12-31'),
        ('June 2018', '2018-06-01..2018-06-30'),
        ('in March', '2026-03-01..2026-03-31'),
        (
            'in August',
            '2025-08-01..2025-08-31',
        ),  # not yet this year: the latest one that has started
        ('in July', '2026-07-01..2026-07-31'),
        ('5 June 2018', '2018-06-05..2018-06-05'),
        ('june 5th 2018', '2018-06-05..2018-06-05'),
        ('summer 2019', '2019-06-01..2019-08-31'),
        ('winter 2021', '2021-12-01..2022-02-28'),
        ('last winter', '2025-12-01..2026-02-28'),
        ('this summer', '2026-06-01..2026-08-31'),
        ('yesterday', '2026-07-14..2026-07-14'),
        ('2 days ago', '2026-07-13..2026-07-13'),
        ('last week', '2026-07-06..2026-07-12'),
        ('3 weeks ago', '2026-06-22..2026-06-28'),
        ('last weekend', '2026-07-11..2026-07-12'),
        ('last month', '2026-06-01..2026-06-30'),
        ('2 months ago', '2026-05-01..2026-05-31'),
        ('last year', '2025-01-01..2025-12-31'),
        ('2 years ago', '2024-01-01..2024-12-31'),
    ],
)
def test_date_phrases(ix, text, want):
    assert chips(sp.parse(text, ix)) == [('date', want)]


def test_may_the_verb_is_not_a_month(ix):
    assert sp.parse('photos I may take', ix)['chips'] == []
    assert chips(sp.parse('in May', ix)) == [('date', '2026-05-01..2026-05-31')]


def test_a_year_after_the_library_year_is_not_a_date(ix):
    assert sp.parse('1984', ix)['chips'] == []
    assert sp.parse('2030', ix)['chips'] == []


def test_relative_base_is_the_library_day():
    later = sp.build_index(vocab(library_day='2027-01-04'))  # a Monday
    assert chips(sp.parse('last week', later)) == [('date', '2026-12-28..2027-01-03')]
    assert chips(sp.parse('last year', later)) == [('date', '2026-01-01..2026-12-31')]


# ------------------------------------------------------------------ dateparser arm


@pytest.mark.parametrize(
    ('phrase', 'ok'),
    [
        ('may', False),
        ('now', False),
        ('2 weeks', True),
        ('next tuesday', True),
        ('sat', False),
        ('march 3', True),
    ],
)
def test_dateparser_confidence_filter(phrase, ok):
    assert sp.accept_dateparser(phrase) is ok


def test_dateparser_finds_a_phrase_our_rules_do_not_have(ix):
    pytest.importorskip('dateparser')
    assert chips(sp.parse('Anna next tuesday', ix)) == [
        ('person', 'P1')
    ]  # own rules alone: no date
    r = sp.parse('Anna next tuesday', ix, use_dateparser=True)
    assert chips(r) == [('person', 'P1'), ('date', '2026-07-21..2026-07-21')]


def test_dateparser_phrase_is_trimmed_of_little_words_and_gets_its_period(ix):
    pytest.importorskip('dateparser')
    r = sp.parse('Anna dec 25 with the Fuji', ix, use_dateparser=True)
    assert chips(r) == [
        ('person', 'P1'),
        ('date', '2025-12-25..2025-12-25'),
        ('camera_make', 'fujifilm'),
    ]
    assert r['words'] == []
    weeks = sp.dateparser_dates('two weeks ago', ix)
    assert weeks == [
        ('two weeks ago', dt.date(2026, 6, 29), dt.date(2026, 7, 5))
    ]  # the period "week"


def test_dateparser_time_of_day_is_refused(ix):
    pytest.importorskip('dateparser')
    assert sp.parse('dinner at 5pm', ix, use_dateparser=True)['chips'] == []
