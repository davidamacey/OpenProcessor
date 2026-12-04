"""Caption contrast over a photo (chapter 12): the WCAG relative luminance and the treatment of a caption."""

from __future__ import annotations

import pytest

from src.domain import print_contrast as pc


def test_the_contrast_of_black_on_white_is_21_and_of_a_colour_on_itself_is_1() -> None:
    white, black = pc.luminance_of('#ffffff'), pc.luminance_of('#000000')
    assert pc.contrast(white, black) == pytest.approx(21.0)
    assert pc.contrast(white, white) == pytest.approx(1.0)
    assert pc.contrast(black, white) == pc.contrast(white, black)


def test_a_caption_that_reads_on_its_backdrop_is_left_alone() -> None:
    assert pc.treat_caption('#ffffff', [0.02] * 20) == pc.Treatment('#ffffff', None)


def test_white_on_a_pale_sky_turns_dark_without_a_backing() -> None:
    got = pc.treat_caption('#ffffff', [0.8] * 20)
    assert got.colour == pc.DARK
    assert got.backing is None
    assert pc.contrast(pc.luminance_of(got.colour), 0.8) >= pc.MIN_CONTRAST


def test_on_a_mid_tone_neither_colour_reads_so_the_caption_gets_an_opaque_backing() -> None:
    got = pc.treat_caption('#ffffff', [0.19] * 20)
    assert got.backing in (pc.LIGHT, pc.DARK)
    assert got.backing != got.colour
    assert pc.contrast(pc.luminance_of(got.colour), pc.luminance_of(got.backing)) >= pc.MIN_CONTRAST


def test_a_dark_backdrop_with_a_tenth_of_bright_cells_is_not_a_backdrop_white_reads_on() -> None:
    cells = [0.02] * 85 + [0.9] * 15
    assert sum(cells) / len(cells) < 0.18  # the mean alone would pass white
    got = pc.treat_caption('#ffffff', cells)
    assert got.backing is not None


def test_a_few_stray_bright_cells_below_the_worst_share_do_not_turn_a_dark_backdrop() -> None:
    cells = [0.02] * 95 + [0.9] * 5
    assert pc.treat_caption('#ffffff', cells) == pc.Treatment('#ffffff', None)


def test_the_worst_contrast_is_the_lowest_tenth_of_the_cells() -> None:
    white = pc.luminance_of('#ffffff')
    cells = [0.0] * 90 + [1.0] * 10
    assert pc.worst_contrast(white, cells) == pytest.approx(1.0)
    assert pc.worst_contrast(white, [0.0] * 100) == pytest.approx(pc.contrast(white, 0.0))
