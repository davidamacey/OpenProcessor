"""The confidence tier of a reading: a pure function of the text, its weakest character and the
profile's cut (run R7: the cut of the dedicated reader was 0.9997 on the OpenALPR dev half, and the
confident tier was not shown, so a profile ships a cut of 0.0 and no reading is confident)."""

from __future__ import annotations

import pytest

from src.domain.region_text import TEXT_TIERS, text_tier


READING = 'QW3RT7YU1OP9'  # 12 characters: synthetic
CUT = 0.9997


def test_with_the_default_cut_of_zero_no_reading_is_confident() -> None:
    assert text_tier(READING, 1.0, 0.0) == 'partial'
    assert text_tier(READING, None, 0.0) == 'partial'


@pytest.mark.parametrize(
    ('char_min', 'expected'),
    [
        (0.9998, 'confident'),
        (CUT, 'confident'),
        (0.9996, 'partial'),
        (0.2, 'partial'),
        (None, 'partial'),
    ],
)
def test_a_reading_at_or_above_the_cut_is_confident_and_otherwise_partial(
    char_min: float | None, expected: str
) -> None:
    assert text_tier(READING, char_min, CUT) == expected


@pytest.mark.parametrize('text', [None, '', '   '])
def test_no_text_is_none_whatever_the_confidence(text: str | None) -> None:
    assert text_tier(text, 0.9999, CUT) == 'none'
    assert text_tier(text, None, 0.0) == 'none'


def test_the_tiers_are_the_ones_the_table_checks() -> None:
    from src.db.models.boxes import TEXT_TIERS as STORED

    assert TEXT_TIERS == STORED == ('confident', 'partial', 'none')
