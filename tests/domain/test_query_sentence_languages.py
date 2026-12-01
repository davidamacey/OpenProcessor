"""The sentence parser in the five other languages: ideograph words, date forms as lists, and the words
files (examples/understand/<language>.json).

The library day is 2026-07-15, a Wednesday, in the northern hemisphere. Every expected value is worked
out beside it. The date phrases beyond our own rules come from ``dateparser`` 1.5.1.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import random
from typing import Any

import pytest

from src.domain import query_sentence as qs, query_sentence_dates as qd, query_sentence_text as qt


TODAY = dt.date(2026, 7, 15)


# ------------------------------------------------------------------ step 1: ideograph words


def test_each_ideograph_is_its_own_word_and_a_latin_run_stops_at_one():
    assert [t.word for t in qt.split('Anna在海边2019年')] == [
        'anna',
        '在',
        '海',
        '边',
        '2019',
        '年',
    ]


def test_typed_ideographs_keep_their_place_among_the_typed_words():
    tokens = qt.split('Anna在海边')
    assert [t.at for t in tokens] == [0, 1, 2, 3]
    assert qt.typed(tokens) == 'Anna 在海边'


def test_a_run_of_ideographs_joins_without_a_space_and_other_words_with_one():
    assert qt.join_words(['安', '娜']) == '安娜'
    assert qt.join_words(['anna', '在', '海', '边']) == 'anna 在海边'
    assert qt.join_words(['a', 'b']) == 'a b'
    assert qt.join_words([]) == ''


def test_folded_keeps_an_ideograph_name_whole_and_candidates_never_split_it():
    assert qt.folded('安娜') == '安娜'
    words = qt.load_words('en')
    names = qt.candidate_names('安娜在海边', words)
    assert '安娜' in names
    assert '安 娜' not in names
    assert '海边' in names


def test_english_words_are_split_as_before():
    assert [t.word for t in qt.split("Anna's café, 2019")] == ['anna', 'cafe', '2019']
    assert qt.folded('Café  au lait') == 'cafe au lait'


# ------------------------------------------------------------------ step 1: dates as lists


def _words_with(**dates: Any) -> qt.Words:
    base = qt.load_words('en')
    return dataclasses.replace(base, dates={**base.dates, **dates})


def _ctx(words: qt.Words) -> qt.Context:
    return qt.Context(TODAY, words, southern=False, first_year=1998)


def test_every_form_of_last_reads_a_season_and_a_period():
    words = _words_with(last=['letzten', 'letzte'], this=['diesen'])
    ctx = _ctx(words)
    summer = ('summer',)
    assert qd.dates_in(['letzte', *summer], ctx)[0][:2] == (0, 2)
    assert qd.dates_in(['letzten', *summer], ctx)[0][:2] == (0, 2)
    assert qd.dates_in(['diesen', *summer], ctx)[0][:2] == (0, 2)
    assert qd.dates_in(['letzte', 'week'], ctx)[0][:2] == (0, 2)


def test_yesterday_and_ago_take_a_list_of_forms():
    words = _words_with(yesterday=['yesterday', 'ayer'], ago=['ago', 'back'])
    ctx = _ctx(words)
    assert qd.dates_in(['ayer'], ctx)[0][2].value == '2026-07-14..2026-07-14'
    assert qd.dates_in(['3', 'days', 'back'], ctx)[0][2].value == '2026-07-12..2026-07-12'


def test_last_after_reads_the_season_or_unit_first_and_then_last():
    ctx = _ctx(_words_with(last_after=True))
    assert qd.dates_in(['summer', 'last'], ctx) == [
        (0, 2, qd.date_reading(dt.date(2025, 6, 1), dt.date(2025, 8, 31)))
    ]
    assert qd.dates_in(['week', 'last'], ctx)[0][2].value == '2026-07-06..2026-07-12'
    assert qd.dates_in(['year', 'last'], ctx)[0][2].value == '2025-01-01..2025-12-31'
    assert qd.dates_in(['weekend', 'last'], ctx)[0][2].value == '2026-07-11..2026-07-12'


def test_last_after_is_off_for_english():
    assert qd.dates_in(['summer', 'last'], _ctx(qt.load_words('en'))) == []


@pytest.mark.parametrize('phrase', ['3周前', '去年', '昨天', '2019年'])
def test_a_phrase_with_an_ideograph_needs_two_characters_not_four(phrase: str):
    assert qd.accept_phrase(phrase, _words_with(relative_cues=['去年', '昨天']))


def test_a_one_ideograph_phrase_and_a_short_latin_phrase_are_not_enough():
    words = qt.load_words('en')
    assert not qd.accept_phrase('周', words)
    assert not qd.accept_phrase('3d', words)
    assert not qd.accept_phrase('in', words)


def test_english_sentences_read_as_before():
    parsed = qs.parse('pizza last summer', qs.Vocabulary(), _ctx(qt.load_words('en')))
    assert [c.kind for c in parsed.chips] == ['date']
    assert parsed.words == ('pizza',)


# ------------------------------------------------------------------ step 2: the words files


def _file(language: str) -> dict[str, Any]:
    return json.loads((qt.WORDS_DIR / f'{language}.json').read_text(encoding='utf-8'))


def _shape_of(file: dict[str, Any]) -> set[str]:
    """The top-level keys and the keys of the ``dates`` block (the other blocks hold words as keys)."""
    return set(file) | {f'dates.{k}' for k in file['dates']}


OTHERS = ['es', 'fr', 'de', 'pt', 'zh']


@pytest.mark.parametrize('language', OTHERS)
def test_every_words_file_has_exactly_the_key_set_of_english(language: str):
    en, other = _file('en'), _file(language)
    assert _shape_of(other) == _shape_of(en)
    assert other['language'] == other['dateparser_language'] == language
    assert other['english_name'] not in ('', 'English')
    assert set(other['dates']['units'].values()) <= set(en['dates']['units'].values())
    assert {'day', 'week', 'month', 'year'} <= set(other['dates']['units'].values())
    for key in ('yesterday', 'last', 'this', 'ago'):
        assert isinstance(other['dates'][key], list)
    assert isinstance(other['dates']['last_after'], bool)


@pytest.mark.parametrize('language', [x for x in OTHERS if x != 'zh'])
def test_a_latin_file_names_every_month_and_season_folded(language: str):
    other = _file(language)
    assert sorted(set(other['months'].values())) == list(range(1, 13))
    assert set(other['seasons'].values()) == {'winter', 'spring', 'summer', 'autumn'}
    for word in (*other['months'], *other['seasons'], *other['little_words']):
        assert qt.fold(word) == word, f'{language}: {word!r} is not stored folded'


def test_the_chinese_file_has_single_ideograph_words_and_no_months_or_seasons():
    zh = _file('zh')
    assert zh['months'] == {}
    assert zh['seasons'] == {}
    assert zh['plural_suffixes'] == []
    for word in (*zh['little_words'], *zh['any_words'], *zh['none_words']):
        assert len(word) == 1, word
    assert {'在', '的', '和', '了', '我', '张', '年', '月', '日'} <= set(zh['little_words'])


def test_the_shipped_languages_are_the_files_but_english():
    assert qt.shipped_languages() == ('de', 'es', 'fr', 'pt', 'zh')


# ---------- sentences (the vocabulary is a fixture; date phrases beyond our own rules by dateparser)

PEOPLE = {'ana': ('p-ana', 'Ana'), 'anna': ('p-anna', 'Anna'), '安娜': ('p-anna-zh', '安娜')}
PLACES = {
    'lisboa': ('locality:1', 'Lisboa'),
    '北京': ('locality:2', '北京'),
}


def _vocab() -> qs.Vocabulary:
    def one(kind: str, table: dict[str, tuple[str, str]]) -> dict[str, list[qs.Reading]]:
        return {
            key: [qs.Reading(kind, v, label, 10, {kind: [v]})] for key, (v, label) in table.items()
        }

    return qs.Vocabulary({'person': one('person', PEOPLE), 'place': one('place', PLACES)})


def _read(sentence: str, language: str) -> qs.Parsed:
    ctx = qt.Context(TODAY, qt.load_words(language), southern=False, first_year=1998)
    return qs.parse(sentence, _vocab(), ctx)


def _chips(parsed: qs.Parsed) -> dict[str, str]:
    return {c.kind: c.readings[0].value for c in parsed.chips}


@pytest.mark.parametrize(
    ('sentence', 'language', 'word'),
    [
        ('Ana en la playa el verano pasado', 'es', 'playa'),
        ('Anna à la plage l’été dernier', 'fr', 'plage'),
        ('Anna am Strand letzten Sommer', 'de', 'strand'),
        ('Ana na praia no verão passado', 'pt', 'praia'),
    ],
)
def test_a_person_a_last_summer_and_the_word_left(sentence: str, language: str, word: str):
    parsed = _read(sentence, language)
    assert _chips(parsed)['person'].startswith('p-an')
    assert _chips(parsed)['date'] == '2025-06-01..2025-08-31'
    assert tuple(w.casefold() for w in parsed.words) == (word,)


@pytest.mark.parametrize(
    ('sentence', 'language', 'span'),
    [
        ('la semana pasada', 'es', '2026-07-06..2026-07-12'),
        ('el año pasado', 'es', '2025-01-01..2025-12-31'),
        ('la semaine dernière', 'fr', '2026-07-06..2026-07-12'),
        ('letzte Woche', 'de', '2026-07-06..2026-07-12'),
        ('a semana passada', 'pt', '2026-07-06..2026-07-12'),
        ('去年', 'zh', '2025-01-01..2025-12-31'),
        ('ayer', 'es', '2026-07-14..2026-07-14'),
        ('hier', 'fr', '2026-07-14..2026-07-14'),
        ('gestern', 'de', '2026-07-14..2026-07-14'),
        ('ontem', 'pt', '2026-07-14..2026-07-14'),
    ],
)
def test_own_rules_read_the_last_period_and_yesterday(sentence: str, language: str, span: str):
    parsed = _read(sentence, language)
    assert [c.readings[0].value for c in parsed.chips] == [span]
    assert parsed.words == ()


@pytest.mark.parametrize(
    ('sentence', 'language'),
    [
        ('hace 3 semanas', 'es'),
        ('il y a 3 semaines', 'fr'),
        ('vor 3 Wochen', 'de'),
        ('há 3 semanas', 'pt'),
        ('3周前', 'zh'),
    ],
)
def test_an_ago_phrase_is_one_date_chip_and_no_word_is_left(sentence: str, language: str):
    parsed = _read(sentence, language)
    assert [c.kind for c in parsed.chips] == ['date']
    assert parsed.words == ()


def test_lisbon_in_may_2019_is_a_place_a_month_and_no_words():
    parsed = _read('fotos de Lisboa en mayo 2019', 'es')
    assert _chips(parsed) == {'place': 'locality:1', 'date': '2019-05-01..2019-05-31'}
    assert parsed.words == ()


def test_chinese_names_and_words():
    parsed = _read('安娜在海边2019年', 'zh')
    assert _chips(parsed) == {'person': 'p-anna-zh', 'date': '2019-01-01..2019-12-31'}
    assert parsed.words == ('海边',) or qt.join_words(parsed.words) == '海边'
    last_year = _read('安娜去年在海边', 'zh')
    assert _chips(last_year) == {'person': 'p-anna-zh', 'date': '2025-01-01..2025-12-31'}
    assert qt.join_words(last_year.words) == '海边'
    mixed = _read('Anna在海边', 'zh')
    assert _chips(mixed) == {'person': 'p-anna'}
    assert qt.join_words(mixed.words) == '海边'


# ---------- the property: nothing typed is lost


def _accounted(text: str, words: qt.Words, parsed: qs.Parsed) -> None:
    """Every word of ``text`` but the little ones is in a chip's typed words or in the leftover words."""
    bag = [t.word for chip in parsed.chips for t in qs.split(chip.typed)]
    bag += [t.word for t in qs.split(qt.join_words(parsed.words))]
    for token in qs.split(text):
        if token.word in words.little:
            continue
        assert token.word in bag, (text, token.word, parsed)
        bag.remove(token.word)


@pytest.mark.parametrize('language', OTHERS)
def test_every_word_of_200_generated_sentences_is_in_a_chip_or_in_the_words(language: str):
    words = qt.load_words(language)
    pool = [
        *words.little,
        *words.any_words,
        *words.none_words,
        *words.months,
        *words.seasons,
        *words.dates['last'],
        *words.dates['units'],
        *words.dates['yesterday'],
        *(t.word for p in PEOPLE for t in qs.split(p)),
        *('2019', '3', 'zebra', 'playa', '海', '边'),
    ]
    rng = random.Random(10)
    pool = [str(w) for w in pool]
    for _ in range(200):
        text = ' '.join(rng.choice(pool) for _ in range(rng.randint(1, 12)))
        parsed = _read(text, language)
        _accounted(text, words, parsed)
