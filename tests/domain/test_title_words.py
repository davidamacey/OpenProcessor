"""The typed words of a title picker become one prefix tsquery string, safe to hand to to_tsquery."""

from __future__ import annotations

import pytest

from src.domain.title_words import (
    MAX_TITLE_WORDS,
    title_matches,
    title_prefix_query,
    without_excluded,
)


@pytest.mark.parametrize(
    ('typed', 'expected'),
    [
        ('sum', 'sum:*'),
        ('  Summer  trip ', 'Summer:* & trip:*'),
        ("o'neil", 'o:* & neil:*'),
        ('São', 'São:*'),
        ('a & b | !c', 'a:* & b:* & c:*'),
        ('(x:*) <-> \\', 'x:*'),
    ],
)
def test_words_become_prefix_terms_with_no_operator_left_in(typed: str, expected: str) -> None:
    assert title_prefix_query(typed) == expected


@pytest.mark.parametrize('typed', [None, '', '   ', '&|!', '___'])
def test_nothing_to_search_for_is_none(typed: str | None) -> None:
    assert title_prefix_query(typed) is None


def test_the_words_are_bounded() -> None:
    query = title_prefix_query(' '.join(f'w{i}' for i in range(50)))
    assert query is not None
    assert query.count(':*') == MAX_TITLE_WORDS


@pytest.mark.parametrize(
    ('typed', 'title', 'matches'),
    [
        (None, 'Favorites', True),
        ('fav', 'Favorites', True),
        ('FAV', 'Favorites', True),
        ('ites', 'Favorites', False),
        ('summer trip', 'Trip, summer 2020', True),
        ('summer x', 'Summer', False),
    ],
)
def test_a_title_that_is_not_stored_is_matched_the_same_way(
    typed: str | None, title: str, matches: bool
) -> None:
    assert title_matches(typed, title) is matches


@pytest.mark.parametrize(
    ('typed', 'expected'),
    [
        ('trip -sintra', 'trip'),
        ('-sintra trip', 'trip'),
        ('trip - sintra', 'trip'),
        ('trip -"old town" beach', 'trip beach'),
        ('trip --sintra', 'trip'),
        ('a trip to e-mail', 'a trip to e-mail'),
        ('-sintra', ''),
        ('', ''),
    ],
)
def test_the_excluded_words_of_a_typed_search_are_dropped(typed: str, expected: str) -> None:
    assert without_excluded(typed) == expected
