"""The window of photos each side of one in a list: nearest first, cut at the list's ends."""

from __future__ import annotations

import pytest

from src.domain.neighbour_window import around


LIST = list('abcdefghij')


def test_nearest_first_on_each_side() -> None:
    assert around(LIST, 5, 3) == (['e', 'd', 'c'], ['g', 'h', 'i'])


def test_a_reach_of_one_is_the_previous_and_next_photo() -> None:
    assert around(LIST, 5, 1) == (['e'], ['g'])


def test_the_window_is_cut_at_the_start_and_the_end() -> None:
    assert around(LIST, 1, 4) == (['a'], ['c', 'd', 'e', 'f'])
    assert around(LIST, 8, 4) == (['h', 'g', 'f', 'e'], ['j'])


def test_the_first_and_last_photo_have_one_empty_side() -> None:
    assert around(LIST, 0, 2) == ([], ['b', 'c'])
    assert around(LIST, 9, 2) == (['i', 'h'], [])


def test_a_reach_longer_than_the_list_returns_all_of_it() -> None:
    assert around(LIST, 4, 25) == (['d', 'c', 'b', 'a'], ['f', 'g', 'h', 'i', 'j'])


def test_a_single_photo_has_no_neighbours() -> None:
    assert around(['only'], 0, 5) == ([], [])


@pytest.mark.parametrize('reach', [0, -1])
def test_a_reach_below_one_is_refused(reach: int) -> None:
    with pytest.raises(ValueError, match='reach'):
        around(LIST, 5, reach)


def test_a_place_outside_the_list_is_refused() -> None:
    with pytest.raises(IndexError):
        around(LIST, 10, 1)
