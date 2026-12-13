"""The pure steps of finding plates on vehicles, shared by the photo pass and the video pass: which vehicle is cut out,
which plates a vehicle keeps, which vehicle holds a plate the whole picture showed, and how the finds of the cuts and
of the whole picture merge. The expectations are those the steps had in ``plate_pass`` before they moved here (the
vehicle is a key, a box and a native long side, so a photo's item and a video's still box are the same thing to
them)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from src.config.library_plates import BOXES_PER_VEHICLE, PLATE_VEHICLE_MIN_PX
from src.domain.plate_finds import VehicleBox, clipped, cut_out, holder_of, keep_plates, merge_finds


@dataclass(frozen=True)
class Plate:
    """The shape of a detector candidate: a box in its frame and a score (``RegionCandidate`` is one)."""

    bbox_norm: tuple[float, float, float, float]
    score: float


def _vehicle(key: int, *, width: float = 1000, height: float = 800) -> VehicleBox:
    """A vehicle ``width`` x ``height`` native pixels in a 4000 x 3000 picture."""
    box = (0.1, 0.1, 0.1 + width / 4000, 0.1 + height / 3000)
    return VehicleBox(key, box, max(width, height))


def _at(key: int, box: tuple[float, float, float, float]) -> VehicleBox:
    """A vehicle of a 576 x 432 picture (the OpenALPR EU size): never long enough to cut out."""
    return VehicleBox(key, box, max((box[2] - box[0]) * 576, (box[3] - box[1]) * 432))


def _plate(score: float, box: tuple[float, float, float, float] = (0.2, 0.7, 0.5, 0.8)) -> Plate:
    return Plate(box, score)


def test_a_vehicle_is_cut_out_and_searched_from_the_fitted_long_side_up() -> None:
    just_over = _vehicle(1, width=PLATE_VEHICLE_MIN_PX, height=100)
    just_under = _vehicle(2, width=PLATE_VEHICLE_MIN_PX - 1, height=100)
    tall = _vehicle(3, width=100, height=PLATE_VEHICLE_MIN_PX)

    assert [cut_out(v) for v in (just_over, just_under, tall)] == [True, False, True]


def test_a_vehicle_keeps_its_two_best_plates() -> None:
    kept = keep_plates([_plate(0.6), _plate(0.9), _plate(0.7)])

    assert [p.score for p in kept] == [0.9, 0.7]
    assert len(kept) == BOXES_PER_VEHICLE


def test_a_plate_mostly_inside_a_vehicle_is_kept_clipped_to_it_and_goes_to_the_smallest() -> None:
    outer = _at(10, (0.0, 0.0, 1.0, 1.0))
    inner = _at(11, (0.2, 0.2, 0.6, 0.6))
    edge = _plate(0.9, (0.5, 0.5, 0.65, 0.55))  # two thirds inside ``inner``

    assert holder_of(edge.bbox_norm, [outer, inner]) is inner
    assert holder_of((0.55, 0.5, 0.75, 0.55), [inner]) is None  # a quarter inside
    assert holder_of((0.5, 0.5, 0.5, 0.5), [outer]) is None  # no area
    assert clipped(edge.bbox_norm, inner.bbox) == pytest.approx((0.5, 0.5, 0.6, 0.55))


def test_a_whole_picture_plate_that_repeats_a_cuts_find_is_that_find_and_the_others_go_to_a_holder() -> (
    None
):
    big = _at(10, (0.2, 0.2, 0.6, 0.6))
    cut_find = _plate(0.9, (0.3, 0.4, 0.5, 0.5))  # already in the picture's frame
    same = _plate(0.7, (0.305, 0.4, 0.505, 0.5))
    other = _plate(0.6, (0.22, 0.25, 0.3, 0.3))

    merged, outside = merge_finds([big], {10: [cut_find]}, [same, other])

    assert outside == 0
    assert [p.score for p in merged[10]] == [0.9, 0.6]  # the cut's find wins the duplicate
    assert merged[10][1].bbox_norm == pytest.approx((0.22, 0.25, 0.3, 0.3))


def test_a_whole_picture_plate_in_no_vehicle_is_counted_and_never_given_to_one() -> None:
    small = _at(10, (0.0, 0.0, 0.2, 0.2))

    merged, outside = merge_finds([small], {}, [_plate(0.9, (0.6, 0.6, 0.8, 0.7))])

    assert merged == {10: []}
    assert outside == 1


def test_a_whole_picture_plate_is_clipped_to_the_vehicle_that_holds_it() -> None:
    inner = _at(11, (0.2, 0.2, 0.6, 0.6))
    edge: Any = _plate(0.9, (0.5, 0.5, 0.65, 0.55))

    merged, _ = merge_finds([inner], {}, [edge])

    assert merged[11][0].bbox_norm == pytest.approx((0.5, 0.5, 0.6, 0.55))
    assert merged[11][0].score == 0.9
