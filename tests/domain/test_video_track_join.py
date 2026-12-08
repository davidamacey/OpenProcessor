"""Joining the photo engine's faces of a still to the video engine's tracked face boxes
(``src/domain/video_track_join.py``)."""

from __future__ import annotations

from src.domain.video_track_join import MIN_IOU, TrackedFace, join_faces


def _box(x: float, y: float, size: float = 0.2) -> tuple[float, float, float, float]:
    return (x, y, x + size, y + size)


def test_a_face_on_a_tracked_box_takes_its_track() -> None:
    engine = [TrackedFace(7, _box(0.1, 0.1)), TrackedFace(9, _box(0.6, 0.5))]
    photo = [_box(0.61, 0.5), _box(0.1, 0.11)]
    assert join_faces(engine, photo) == [9, 7]


def test_a_face_no_engine_box_overlaps_enough_gets_no_track() -> None:
    engine = [TrackedFace(1, (0.0, 0.0, 0.5, 0.4))]
    photo = [(0.0, 0.0, 0.5, 1.0)]  # the same width, taller: IoU 0.4
    assert join_faces(engine, photo) == [None]


def test_the_boundary_is_inclusive() -> None:
    engine = [TrackedFace(3, (0.0, 0.0, 1.0, 0.5))]
    photo = [(0.0, 0.0, 1.0, 1.0)]  # IoU exactly 0.5
    assert MIN_IOU == 0.5
    assert join_faces(engine, photo) == [3]


def test_one_engine_box_serves_one_face_the_better_overlap() -> None:
    engine = [TrackedFace(5, _box(0.3, 0.3, 0.3))]
    photo = [_box(0.31, 0.3, 0.3), _box(0.34, 0.3, 0.3)]
    assert join_faces(engine, photo) == [5, None]


def test_assignment_is_global_not_greedy() -> None:
    # Face A overlaps engine box 1 at 0.90 and box 2 at 0.67; face B overlaps box 1 at 0.80 and box 2
    # at 0.47 (under the bar). Taking the best pair first would track A and drop B; the pairing that
    # keeps both faces tracked has the larger total overlap.
    box_one = TrackedFace(1, (0.5, 0.0, 0.9, 0.4))
    box_two = TrackedFace(2, (0.4, 0.0, 0.8, 0.4))
    face_a = (0.479, 0.0, 0.879, 0.4)
    face_b = (0.5444, 0.0, 0.9444, 0.4)
    assert join_faces([box_one, box_two], [face_a, face_b]) == [2, 1]


def test_a_box_with_no_track_is_not_a_candidate() -> None:
    assert join_faces([TrackedFace(0, _box(0.1, 0.1))], [_box(0.1, 0.1)]) == [None]


def test_nothing_on_either_side_joins_nothing() -> None:
    assert join_faces([], [_box(0.1, 0.1)]) == [None]
    assert join_faces([TrackedFace(1, _box(0.1, 0.1))], []) == []
