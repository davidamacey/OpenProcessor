"""The geometry of a crop preview: padding, the size bounds and where the box sits in the cut."""

from __future__ import annotations

import pytest

from src.domain.preview_geometry import box_in_preview, long_side, padded_pixel_box, target_scale


def test_the_padding_is_a_share_of_the_box_and_stops_at_the_image_edge() -> None:
    context, box = padded_pixel_box((0.5, 0.5, 0.6, 0.6), 400, 300, 0.5)
    assert box == (200, 150, 240, 180)
    assert context == (180, 135, 260, 195)
    corner, _ = padded_pixel_box((0.0, 0.0, 0.1, 0.1), 400, 300, 5.0)
    assert corner[:2] == (0, 0)
    far, _ = padded_pixel_box((0.9, 0.9, 1.0, 1.0), 400, 300, 5.0)
    assert far[2:] == (400, 300)


def test_a_box_with_no_area_is_refused() -> None:
    with pytest.raises(ValueError, match='invalid bbox'):
        padded_pixel_box((0.5, 0.5, 0.5, 0.5), 400, 300, 0.6)
    with pytest.raises(ValueError, match='invalid bbox'):
        box_in_preview((0.5, 0.5, 0.5, 0.5), 400, 300, 0.6)


@pytest.mark.parametrize(('longest', 'expected'), [(10, 32.0), (500, 1.0), (4000, 0.25)])
def test_the_scale_brings_the_longest_side_into_range(longest: int, expected: float) -> None:
    assert target_scale(longest, 320, 1000) == pytest.approx(expected)


def test_a_box_in_the_middle_sits_in_the_middle_of_its_padded_cut() -> None:
    # pixels (200, 150)-(240, 180) grown by half its size: cut (180, 135)-(260, 195), 80 x 60
    box = box_in_preview((0.5, 0.5, 0.6, 0.6), 400, 300, 0.5)
    assert box == pytest.approx((20 / 80, 15 / 60, 60 / 80, 45 / 60))


def test_a_box_at_the_far_edge_ends_at_the_cut_edge() -> None:
    # pixels (360, 270)-(400, 300): the pad cannot grow past the photo, so the box touches the
    # right and bottom edge of the cut
    box = box_in_preview((0.9, 0.9, 1.0, 1.0), 400, 300, 1.0)
    assert box[2] == pytest.approx(1.0)
    assert box[3] == pytest.approx(1.0)
    assert box[0] == pytest.approx(40 / 80)
    assert box[1] == pytest.approx(30 / 60)


def test_a_pad_that_clamps_at_the_near_corner_starts_the_box_at_the_pad_size() -> None:
    # pixels (0, 0)-(40, 30), pad 5.0 wants 200 and 150 more on each side but only the far side
    # has room: the cut is (0, 0)-(240, 180)
    box = box_in_preview((0.0, 0.0, 0.1, 0.1), 400, 300, 5.0)
    assert box == pytest.approx((0.0, 0.0, 40 / 240, 30 / 180))


def test_no_padding_makes_the_box_the_whole_cut() -> None:
    assert box_in_preview((0.25, 0.25, 0.75, 0.75), 400, 300, 0.0) == (0.0, 0.0, 1.0, 1.0)


def test_a_sub_pixel_box_still_has_a_place() -> None:
    box = box_in_preview((0.5004, 0.5, 0.5009, 0.52), 400, 300, 0.6)
    assert 0.0 <= box[0] < box[2] <= 1.0
    assert 0.0 <= box[1] < box[3] <= 1.0


def test_the_long_side_is_the_plain_crops_longest_edge_in_pixels() -> None:
    assert long_side((0.1, 0.2, 0.5, 0.6), 400, 300) == 160
    assert long_side((0.0, 0.0, 0.25, 1.0), 400, 300) == 300
    assert long_side((0.9, 0.9, 1.0, 1.0), 400, 300) == 40
