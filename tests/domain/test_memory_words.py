"""The words of the today card: one for every reason of the wire and the database, the years in the sentence."""

from __future__ import annotations

import typing

import pytest

from src.db.models.library_memories import SURFACE_REASONS
from src.domain import memory_words
from src.schemas.curation.library_create import MemoryKind
from src.schemas.curation.library_today import SurfacedReason


def test_the_wire_and_the_database_list_the_same_reasons() -> None:
    assert set(typing.get_args(SurfacedReason)) == set(SURFACE_REASONS)


CASES = [
    ('new', 'trip', None),
    ('anniversary', 'trip', 1),
    ('anniversary', 'trip', 5),
    ('occasion', 'birthday', 1),
    ('occasion', 'holiday', 4),
    ('occasion', 'on_this_day', None),
    ('occasion', 'calendar', None),
    ('rediscover', 'rediscover', None),
    ('tradition', 'tradition', None),
    ('tradition', 'tradition', 3),
    ('year_in_review', 'period', None),
]


def test_every_reason_of_the_wire_has_a_sentence() -> None:
    assert {reason for reason, _kind, _years in CASES} == set(typing.get_args(SurfacedReason))


@pytest.mark.parametrize(('reason', 'kind', 'years'), CASES)
def test_a_sentence_is_whole(reason: str, kind: str, years: int | None) -> None:
    sentence = memory_words.reason_sentence('en', reason, kind, years)
    assert sentence
    assert '{' not in sentence


def test_the_years_are_in_the_sentence_and_one_year_is_singular() -> None:
    assert memory_words.reason_sentence('en', 'anniversary', 'trip', 5) == '5 years ago this week'
    assert memory_words.reason_sentence('en', 'anniversary', 'trip', 1) == '1 year ago this week'
    assert memory_words.reason_sentence('en', 'new', 'trip', None) == 'New'
    assert (
        memory_words.reason_sentence('en', 'occasion', 'birthday', 2) == 'A birthday, 2 years ago'
    )
    assert memory_words.reason_sentence('en', 'occasion', 'on_this_day', None) == 'On this day'


def test_a_tradition_without_years_has_its_plain_sentence() -> None:
    assert (
        memory_words.reason_sentence('en', 'tradition', 'tradition', None) == 'A yearly tradition'
    )
    assert memory_words.reason_sentence('en', 'tradition', 'tradition', 3) == 'Again after 3 years'


def test_a_birthday_names_the_age_when_it_is_known() -> None:
    assert memory_words.birthday_label('en', 'Ana', 7) == 'Ana turns 7'
    assert memory_words.birthday_label('en', 'Ana', None) == "Ana's birthday"


def test_every_kind_of_the_wire_has_a_noun_for_the_ranking_sentence() -> None:
    assert set(memory_words.RANKING_KIND_NOUNS['en']) == set(typing.get_args(MemoryKind))
    got = memory_words.ranking_kind_sentence('en', 'trip', 12, 14)
    assert got == 'You saved 12 of 14 trip memories'


def test_only_not_enough_and_no_gain_carry_a_reason_and_the_refusal_names_the_state() -> None:
    for state in ('offered', 'on', 'off'):
        assert memory_words.ranking_reason('en', state) is None
    for state in ('not_enough', 'no_gain'):
        assert memory_words.ranking_refusal('en', state) == memory_words.ranking_reason('en', state)
    assert memory_words.ranking_refusal('en', 'off') == memory_words.RANKING_REASONS['en']['no_fit']
