"""A person named in an entry's title: who is named, and what the bonus does to the score."""

from __future__ import annotations

import pytest

from src.domain import calendar_matching as cm


PEOPLE = {1: 'Rosa', 2: 'Grandma Rosa', 3: 'Ros', 4: 'Zoë', 5: 'Al', 6: 'Ana Li', 7: 'José Silva'}


def test_a_title_names_the_people_whose_every_name_word_is_in_it() -> None:
    index = cm.NameIndex(PEOPLE)
    assert cm.names_in('Visit Grandma Rosa', index) == [1, 2]


def test_a_part_of_a_word_is_not_a_name() -> None:
    index = cm.NameIndex(PEOPLE)
    assert 3 not in cm.names_in('Visit Grandma Rosa', index)
    assert cm.names_in('Rosary evening', index) == []
    assert cm.names_in('Rosalind and friends', index) == []


def test_a_name_is_read_without_case_or_accents() -> None:
    index = cm.NameIndex(PEOPLE)
    assert cm.names_in('ZOE`s party', index) == [4]
    assert cm.names_in('Dinner with JOSE SILVA', index) == [7]
    assert cm.names_in('dinner at josé silva', index) == [7]


def test_two_people_in_one_title_are_both_named() -> None:
    index = cm.NameIndex(PEOPLE)
    assert cm.names_in('Rosa and Zoe at the lake', index) == [1, 4]


def test_a_name_with_a_word_under_three_characters_is_never_named() -> None:
    index = cm.NameIndex(PEOPLE)
    assert cm.names_in('Al and Ana Li at the lake', index) == []


def test_a_name_must_be_whole_not_only_its_first_word() -> None:
    index = cm.NameIndex(PEOPLE)
    assert cm.names_in('Grandma at the lake', index) == []
    assert cm.names_in('Jose at the lake', index) == []


def test_a_name_in_another_script_is_kept() -> None:
    index = cm.NameIndex({9: 'Дима'})
    assert cm.names_in('День рождения Дима', index) == [9]


def test_the_people_bonus_is_added_once_and_the_reason_holds_counts_only() -> None:
    plain = cm.score_of(9, 10, None)
    named = cm.score_of(9, 10, None, people=2, named=3)
    assert plain is not None
    assert named is not None
    assert named.score == pytest.approx(plain.score + cm.PEOPLE_BONUS, abs=1e-4)
    assert named.reasons[-1] == {
        'label': cm.PEOPLE_LABEL,
        'value': '2 of 3 named in the title are in the photos',
    }
    assert len([r for r in named.reasons if r['label'] == cm.PEOPLE_LABEL]) == 1


def test_the_score_stays_at_most_one() -> None:
    top = cm.score_of(10, 10, 'Sintra', people=1, named=1)
    assert top is not None
    assert top.score == 1.0


def test_a_score_without_people_is_what_it_was() -> None:
    assert cm.score_of(9, 10, 'Sintra') == cm.score_of(9, 10, 'Sintra', people=0, named=2)
    assert cm.score_of(9, 10, None) is not None
    assert cm.score_of(9, 10, None).reasons == [  # type: ignore[union-attr]
        {'label': 'Photos inside the entry', 'value': '90%'}
    ]
    assert cm.score_of(5, 10, None, people=1, named=1) is None
