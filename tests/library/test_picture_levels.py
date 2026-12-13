"""``picture_levels``: the picture pyramid of a photo, on the editor's existing whole-frame cuts (plan 17 section 4)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.domain.picture_levels import EDITOR_LEVELS, PREVIEW_SIDE, picture_levels


def test_the_levels_are_the_editors_values_above_the_preview() -> None:
    assert (PREVIEW_SIDE, EDITOR_LEVELS) == (1600, (1280, 2560, 4096, 8192))
    got = picture_levels(6000, 4000)
    assert [(lv.max_dim, lv.width, lv.height) for lv in got] == [
        (None, 1600, 1067),
        (2560, 2560, 1707),
        (4096, 4096, 2731),
        (8192, 6000, 4000),
    ]


def test_the_pyramid_ends_at_the_first_level_at_or_above_the_long_side() -> None:
    got = picture_levels(3000, 2000)
    assert [lv.max_dim for lv in got] == [None, 2560, 4096]
    assert (got[-1].width, got[-1].height) == (3000, 2000)


def test_a_photo_no_longer_than_the_preview_has_only_the_preview() -> None:
    got = picture_levels(1200, 800)
    assert [(lv.max_dim, lv.width, lv.height) for lv in got] == [(None, 1200, 800)]
    assert [lv.max_dim for lv in picture_levels(1600, 900)] == [None]


def test_a_tall_photo_is_scaled_by_its_long_side() -> None:
    got = picture_levels(2000, 6000)
    assert [(lv.width, lv.height) for lv in got] == [
        (533, 1600),
        (853, 2560),
        (1365, 4096),
        (2000, 6000),
    ]


def test_a_photo_longer_than_the_top_level_stops_at_the_top_level() -> None:
    got = picture_levels(12000, 9000)
    assert (got[-1].max_dim, got[-1].width, got[-1].height) == (8192, 8192, 6144)


def test_the_levels_are_listed_from_the_smallest_to_the_largest() -> None:
    widths = [lv.width for lv in picture_levels(9000, 6000)]
    assert widths == sorted(widths)


@pytest.mark.parametrize('size', [(0, 10), (10, 0), (-1, 5)])
def test_a_size_that_is_not_positive_has_no_pyramid(size: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match='positive'):
        picture_levels(*size)


def test_the_editor_asks_for_the_same_levels() -> None:
    """The frontend keeps the editor's values in ``zoomPan.ts``; both lists name the same four cuts."""
    zoom_pan = Path(__file__).resolve().parents[2] / 'frontend/src/lib/library/zoomPan.ts'
    found = re.search(r'EDITOR_LEVELS\s*=\s*\[([^\]]+)\]', zoom_pan.read_text())
    assert found is not None
    assert tuple(int(v) for v in found.group(1).split(',')) == EDITOR_LEVELS
