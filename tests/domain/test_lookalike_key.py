"""The look-alike search key of a plate fold (plan 15 section 4.6): a search aid, never a merge of entries.

The key replaces the eight letters that read like a digit by that digit. Folds stay as the reading gave them
(``fold`` is unchanged), so two different real plates remain two entries; only a search compares keys.
"""

from __future__ import annotations

import pytest

from src.config.library_plates import LIBRARY_PLATE_PROFILE, PLATE_LOOKALIKES
from src.domain.region_text import fold, lookalike_key


def test_the_map_is_the_eight_letters_the_owner_named() -> None:
    assert PLATE_LOOKALIKES == {
        'O': '0',
        'Q': '0',
        'D': '0',
        'I': '1',
        'Z': '2',
        'S': '5',
        'G': '6',
        'B': '8',
    }


def test_the_map_is_letters_to_digits_and_idempotent() -> None:
    assert all(k.isascii() and k.isupper() for k in PLATE_LOOKALIKES)
    assert all(v.isdecimal() for v in PLATE_LOOKALIKES.values())
    assert not set(PLATE_LOOKALIKES) & set(PLATE_LOOKALIKES.values())


@pytest.mark.parametrize(
    ('fold_text', 'key'),
    [('', ''), ('ABD123', 'A80123'), ('OQDIZSGB', '00012568'), ('KX7', 'KX7'), ('0158', '0158')],
)
def test_the_key_replaces_each_lookalike_letter(fold_text: str, key: str) -> None:
    assert lookalike_key(fold_text) == key


@pytest.mark.parametrize('fold_text', ['ABD123', 'OQDIZSGB', 'KX7', '', 'S5O0'])
def test_the_key_is_idempotent(fold_text: str) -> None:
    assert lookalike_key(lookalike_key(fold_text)) == lookalike_key(fold_text)


def test_a_reading_with_lookalikes_finds_the_clear_plate_through_the_key() -> None:
    confusables = LIBRARY_PLATE_PROFILE.text_confusables
    assert lookalike_key(fold('A8C-1O2', confusables)) == lookalike_key(fold('ABC102', confusables))


def test_the_stored_fold_is_not_changed_by_the_look_alike_map() -> None:
    confusables = LIBRARY_PLATE_PROFILE.text_confusables
    assert not confusables
    assert fold('ABD123', confusables) == 'ABD123'
    assert fold('AB0123', confusables) == 'AB0123'
    assert fold('ABD123', confusables) != fold('AB0123', confusables)
    assert lookalike_key('ABD123') == lookalike_key('AB0123')
