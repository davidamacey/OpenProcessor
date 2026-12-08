"""Which detection a drawn box is: the best overlap, at least 0.3, else none."""

from __future__ import annotations

import pytest

from src.domain import face_draw as fd


def test_the_overlap_of_two_boxes_is_intersection_over_union() -> None:
    assert fd.iou((0.0, 0.0, 0.5, 0.5), (0.0, 0.0, 0.5, 0.5)) == 1.0
    assert fd.iou((0.0, 0.0, 0.5, 0.5), (0.5, 0.5, 1.0, 1.0)) == 0.0
    assert fd.iou((0.0, 0.0, 0.2, 0.2), (0.1, 0.0, 0.3, 0.2)) == pytest.approx(1 / 3)


def test_the_detection_that_overlaps_the_drawn_box_most_is_chosen() -> None:
    drawn = (0.40, 0.40, 0.60, 0.60)
    found = [(0.0, 0.0, 0.1, 0.1), (0.42, 0.40, 0.62, 0.60), (0.40, 0.40, 0.60, 0.70)]
    assert fd.best_match(drawn, found) == 1


def test_a_detection_that_overlaps_less_than_the_floor_is_none() -> None:
    drawn = (0.40, 0.40, 0.60, 0.60)
    # 0.2 wide boxes shifted by 0.14: intersection 0.06 x 0.2, union 0.068: about 0.176
    assert fd.best_match(drawn, [(0.54, 0.40, 0.74, 0.60)]) is None
    assert fd.best_match(drawn, []) is None


def test_an_overlap_of_exactly_the_floor_counts() -> None:
    # intersection 0.3 of a union of 1.0
    assert fd.iou((0.0, 0.0, 0.5, 1.0), (0.2, 0.0, 0.7, 1.0)) == pytest.approx(0.3 / 0.7)
    assert fd.best_match((0.0, 0.0, 1.0, 0.3), [(0.0, 0.0, 1.0, 1.0)]) == 0
    assert fd.iou((0.0, 0.0, 1.0, 0.3), (0.0, 0.0, 1.0, 1.0)) == pytest.approx(fd.MIN_IOU)


def test_the_first_of_two_equal_overlaps_wins() -> None:
    drawn = (0.0, 0.0, 0.2, 0.2)
    assert fd.best_match(drawn, [(0.0, 0.0, 0.2, 0.2), (0.0, 0.0, 0.2, 0.2)]) == 0


def test_a_name_is_tidied_and_an_empty_one_is_refused() -> None:
    assert fd.tidy_name('  Grandma   Rose ') == 'Grandma Rose'
    with pytest.raises(ValueError, match='letter'):
        fd.tidy_name('   ')
