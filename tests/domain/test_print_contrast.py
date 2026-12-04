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
    assert pc.treat_caption('#ffffff', 0.02) == pc.Treatment('#ffffff', None)


def test_white_on_a_pale_sky_turns_dark_without_a_backing() -> None:
    got = pc.treat_caption('#ffffff', 0.8)
    assert got.colour == pc.DARK
    assert got.backing is None
    assert pc.contrast(pc.luminance_of(got.colour), 0.8) >= pc.MIN_CONTRAST


def test_on_a_mid_tone_neither_colour_reads_so_the_caption_gets_an_opaque_backing() -> None:
    got = pc.treat_caption('#ffffff', 0.19)
    assert got.backing in (pc.LIGHT, pc.DARK)
    assert got.backing != got.colour
    assert pc.contrast(pc.luminance_of(got.colour), pc.luminance_of(got.backing)) >= pc.MIN_CONTRAST
