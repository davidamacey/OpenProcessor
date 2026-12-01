"""The sentence parser in the five other languages: ideograph words, date forms as lists, and the words
files (examples/understand/<language>.json).

The library day is 2026-07-15, a Wednesday, in the northern hemisphere. Every expected value is worked
out beside it. The date phrases beyond our own rules come from ``dateparser`` 1.5.1.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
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
