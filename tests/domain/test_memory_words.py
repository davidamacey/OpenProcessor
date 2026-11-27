"""The words of the today card: one for every reason of the wire and the database, the years in the sentence."""

from __future__ import annotations

import typing

import pytest

from src.db.models.library_memories import SURFACE_REASONS
from src.domain import memory_words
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
