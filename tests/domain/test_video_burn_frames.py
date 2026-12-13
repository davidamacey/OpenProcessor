"""The boxes the burn-in draws on each frame of a video (plan 15 section 4.11, ``video_burn.frame_boxes``).

Between two samples of one track no more than two intervals apart the box moves linearly; each frame's box is the
union over ``[t - BURN_PAD_S, t + BURN_PAD_S]``, grown by the margin of its kind; before the first sample and after
the last the end box is held for one interval and grown by ``BURN_EDGE_GROW`` first.
"""

from __future__ import annotations

import math

from src.domain.redaction import Covered, pixel_rects
from src.domain.redaction_track import (
    FACE_MARGIN,
    PLATE_MARGIN,
    BestStill,
    Kind,
    Sample,
    Style,
    TrackSamples,
    VehicleTrack,
    track_samples,
)
from src.domain.region_boxes import expand_box
from src.domain.video_burn import BURN_EDGE_GROW, BURN_PAD_S, frame_boxes


W, H = 1920, 1080
FACE: dict[Kind, Style] = {'face': 'blur'}
PLATE_COVER: dict[Kind, Style] = {'plate': 'cover'}
PLATE_BLUR: dict[Kind, Style] = {'plate': 'blur'}


def _face(*samples: tuple[float, tuple[float, float, float, float]]) -> TrackSamples:
    return TrackSamples('face', 'face_track:1', tuple(Sample(t, box) for t, box in samples))


def _px(box: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    return (
        math.floor(box[0] * W),
        math.floor(box[1] * H),
        math.ceil(box[2] * W),
        math.ceil(box[3] * H),
    )


def _covers(found: list, box: tuple[float, float, float, float]) -> bool:
    x1, y1, x2, y2 = _px(box)
    return any(
        r.rect.x1 <= x1 and r.rect.y1 <= y1 and r.rect.x2 >= x2 and r.rect.y2 >= y2 for r in found
    )


def _lerp(a: tuple, b: tuple, f: float) -> tuple[float, float, float, float]:
    return tuple(p + (q - p) * f for p, q in zip(a, b, strict=True))


def test_a_linearly_moving_box_is_covered_at_every_frame() -> None:
    start, end = (0.10, 0.40, 0.20, 0.55), (0.60, 0.30, 0.70, 0.45)
    times = [i / 30 for i in range(31)]
    found = frame_boxes([_face((0.0, start), (1.0, end))], FACE, 1.0, times, W, H)
    for index, t in enumerate(times):
        assert _covers(found.get(index, []), _lerp(start, end, t)), t
    assert all(r.rect.style == 'blur' and r.track == 'face_track:1' for r in found[15])


def test_the_time_pad_reaches_half_a_second_beyond_the_edge_hold_and_no_further() -> None:
    box = (0.40, 0.40, 0.50, 0.50)
    interval = 0.2
    first = 10.0
    inside_pad = first - interval - BURN_PAD_S + 0.1
    beyond_pad = first - interval - BURN_PAD_S - 0.05
    found = frame_boxes([_face((first, box))], FACE, interval, [beyond_pad, inside_pad], W, H)
    assert 0 not in found
    assert found[1]


def test_the_edge_hold_grows_the_end_box_before_the_kind_margin() -> None:
    box = (0.40, 0.40, 0.50, 0.50)
    found = frame_boxes([_face((10.0, box))], FACE, 1.0, [9.2], W, H)
    held = expand_box(expand_box(box, BURN_EDGE_GROW), FACE_MARGIN)
    assert [r.rect for r in found[0]] == pixel_rects([Covered('face', 'blur', held)], W, H)


def test_two_samples_two_intervals_apart_are_interpolated() -> None:
    a, b = (0.10, 0.10, 0.20, 0.20), (0.70, 0.10, 0.80, 0.20)
    found = frame_boxes([_face((0.0, a), (2.0, b))], FACE, 1.0, [1.0], W, H)
    assert _covers(found[0], _lerp(a, b, 0.5))


def test_no_box_is_interpolated_across_a_gap_longer_than_two_intervals() -> None:
    a, b = (0.10, 0.10, 0.20, 0.20), (0.70, 0.10, 0.80, 0.20)
    found = frame_boxes([_face((0.0, a), (5.0, b))], FACE, 1.0, [2.5], W, H)
    assert 0 not in found


def test_a_plate_place_is_mapped_onto_the_vehicle_and_grown_by_the_plate_margin() -> None:
    vehicle = (0.20, 0.20, 0.60, 0.60)
    plate = (0.30, 0.50, 0.50, 0.55)  # the middle of the vehicle's lower part, on the best still
    track = VehicleTrack(3, (10.0, *vehicle), BestStill(vehicle, (plate,)))
    tracks = track_samples([], [track], frame_px=(W, H), search_min_px=40)
    found = frame_boxes(tracks, PLATE_COVER, 1.0, [10.0], W, H)
    held = expand_box(expand_box(plate, BURN_EDGE_GROW), PLATE_MARGIN)
    assert [r.rect for r in found[0]] == pixel_rects([Covered('plate', 'cover', held)], W, H)
    assert found[0][0].track == 'vehicle:3:0'


def test_a_subject_whose_style_is_show_is_not_drawn() -> None:
    found = frame_boxes([_face((0.0, (0.1, 0.1, 0.2, 0.2)))], PLATE_BLUR, 1.0, [0.0], W, H)
    assert found == {}
