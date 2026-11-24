"""Look-alike characters fold to one key, so a search finds a reading however the reader confused
them; every reading here is synthetic (12 characters, or a character outside A to Z and 0 to 9)."""

from __future__ import annotations

import pytest

from src.domain.region_text import fold, match_fields


CONFUSABLES = {'O': '0', 'I': '1', 'B': '8', 'S': '5', 'Z': '2'}
READING = 'QW3RT7YU1OP9'


@pytest.mark.parametrize(
    'variant',
    [
        'QW3RT7YUIOP9',  # I for 1
        'QW3RT7YU10P9',  # 0 for O
        'qw3 rt7-yu1·op9',  # case, spaces, separators
        'QW3RT7YÙ1OP9',  # an accent
    ],
)
def test_a_look_alike_reading_folds_to_the_key_of_the_reading(variant: str) -> None:
    assert fold(variant, CONFUSABLES) == fold(READING, CONFUSABLES)


@pytest.mark.parametrize('other', ['QW3RT7YU1OP8', 'QW3RT7YU1OP', 'XW3RT7YU1OP9'])
def test_a_different_character_folds_apart(other: str) -> None:
    assert fold(other, CONFUSABLES) != fold(READING, CONFUSABLES)


def test_the_stored_key_is_the_one_a_query_is_folded_to() -> None:
    stored = match_fields('QW3-RT7 YUI OP9', CONFUSABLES)

    assert stored['text_fold'] == fold('QW3RT7YU10P9', CONFUSABLES)
    assert stored['text_norm'] == 'QW3RT7YUIOP9'


def test_folding_twice_changes_nothing() -> None:
    once = fold(READING, CONFUSABLES)

    assert fold(once, CONFUSABLES) == once
