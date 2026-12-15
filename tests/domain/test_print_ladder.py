"""The print crop ladder and the resolution levels (``INTERFACE.md`` fact 4 and section 6 rule 4)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import pytest

from src.domain.derived_keys import MAX_CUT_MAX_SIDE
from src.domain.print_geometry import (
    LADDER,
    PPI_OK,
    PPI_SOFT,
    exact_side,
    ladder_side,
    level_of,
    ppi_of,
)
from src.domain.print_words import RESOLUTION_WORDS
from src.services.library.render.ffmpeg_graph import PRESET_SIZE, crop_max_side


if TYPE_CHECKING:
    from src.domain.memory_timeline import Preset


def test_the_ladder_is_the_fixed_list_and_ends_at_the_engines_cap() -> None:
    assert LADDER == (
        600, 900, 1200, 1500, 1800, 2100, 2400, 3000, 3600, 4200, 4800, 6000, 7200, 8192,
    )  # fmt: skip
    assert LADDER[-1] == MAX_CUT_MAX_SIDE
    assert list(LADDER) == sorted(set(LADDER))


def test_the_ladder_never_holds_a_size_a_slideshow_asks() -> None:
    slideshow = {crop_max_side(cast('Preset', p)) for p in PRESET_SIZE}
    slideshow |= {math.ceil(1.12 * max(size)) for size in PRESET_SIZE.values()}
    assert 2151 in slideshow
    assert not slideshow & set(LADDER)


@pytest.mark.parametrize(
    ('needed', 'crop', 'asked'),
    [
        (2100, 6000, 2100),  # an exact rung
        (2101, 6000, 2400),  # the next rung up
        (1, 6000, 600),  # a tiny slot still asks the lowest rung
        (9000, 20000, 8192),  # beyond the cap: the cap
        (2400, 1000, 1200),  # the crop holds fewer pixels: its own pixels set the ask
        (2400, 600, 600),
        (2400, 599, 600),
    ],
)
def test_ladder_side_is_the_lowest_rung_that_serves_the_slot_or_the_crop(
    needed: int, crop: int, asked: int
) -> None:
    assert ladder_side(needed, crop) == asked


def test_ladder_side_never_asks_more_than_the_crop_and_slot_can_use() -> None:
    for needed in range(1, 9000, 37):
        for crop in (400, 1500, 4000, 8192, 9999):
            asked = ladder_side(needed, crop)
            assert asked in LADDER
            assert asked >= min(needed, crop, LADDER[-1])
            lower = [r for r in LADDER if r < asked]
            assert not lower or lower[-1] < min(needed, crop, LADDER[-1])


@pytest.mark.parametrize(
    ('ppi', 'level'),
    [(299.0, 'soft'), (300.0, 'ok'), (149.0, 'low'), (150.0, 'soft'), (600.0, 'ok'), (0.0, 'low')],
)
def test_levels_split_at_300_and_150(ppi: float, level: str) -> None:
    assert (PPI_OK, PPI_SOFT) == (300, 150)
    assert level_of(ppi) == level
    assert level in RESOLUTION_WORDS


def test_a_float_a_hair_under_300_still_reads_ok() -> None:
    assert level_of(299.999) == 'ok'


def test_ppi_is_pixels_over_inches() -> None:
    assert ppi_of(3000, 10.0) == pytest.approx(300.0)
    assert ppi_of(2100, 7.0) == pytest.approx(300.0)
    with pytest.raises(ValueError, match='inches'):
        ppi_of(100, 0.0)


@pytest.mark.parametrize(
    ('needed', 'crop', 'asked'),
    [
        (1772, 6000, 1772),  # a metric print: exactly its pixels, no rung
        (2126, 6000, 2126),
        (3544, 6000, 3544),
        (2400, 1000, 1000),  # the crop holds fewer: its own pixels
        (9000, 20000, 8192),  # beyond the cap: the cap
    ],
)
def test_exact_side_is_what_the_print_needs_or_the_crops_own_pixels(
    needed: int, crop: int, asked: int
) -> None:
    assert exact_side(needed, crop) == asked
