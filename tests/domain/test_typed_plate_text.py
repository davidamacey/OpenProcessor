"""The rules a person's typed reading of a plate must meet (``src/domain/typed_plate_text.py``)."""

from __future__ import annotations

import pytest

from src.domain.typed_plate_text import MAX_CHARS, TypedTextError, checked_text


def test_a_plate_with_a_hyphen_or_a_space_is_kept_as_typed_but_trimmed() -> None:
    assert checked_text('  ab-123 ') == 'ab-123'
    assert checked_text('AB 12 CD') == 'AB 12 CD'


@pytest.mark.parametrize('text', ['', '   ', '--', '. .'])
def test_a_text_with_no_letter_or_digit_is_refused_as_empty(text: str) -> None:
    with pytest.raises(TypedTextError) as caught:
        checked_text(text)
    assert caught.value.code == 'text_charset'


@pytest.mark.parametrize('text', ['AB<1>', 'AB;12', 'AB\n12', 'AB_12', 'AB/12'])
def test_a_character_a_plate_does_not_hold_is_refused(text: str) -> None:
    with pytest.raises(TypedTextError) as caught:
        checked_text(text)
    assert caught.value.code == 'text_charset'


def test_a_text_over_the_length_is_refused() -> None:
    assert checked_text('A' * MAX_CHARS) == 'A' * MAX_CHARS
    with pytest.raises(TypedTextError) as caught:
        checked_text('A' * (MAX_CHARS + 1))
    assert caught.value.code == 'text_length'


def test_letters_beyond_ascii_are_plate_letters() -> None:
    assert checked_text('ÅB 123') == 'ÅB 123'
