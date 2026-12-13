"""The redaction track rules: samples per subject, the spans the player draws, the boxes on one frame."""

from __future__ import annotations

import pytest

from src.domain.redaction_track import (
    BestStill,
    FaceBox,
    Kind,
    Style,
    TrackSamples,
    VehicleTrack,
    boxes_at,
    display_spans,
    face_tracks,
    grown,
    has_no_samples,
    style_of,
    track_samples,
    vehicle_tracks,
)


FRAME = (1920, 1080)
FLOOR = 534
STYLES: dict[Kind, Style] = {'face': 'blur', 'plate': 'cover'}


def _flat(*samples: tuple[float, tuple[float, float, float, float]]) -> tuple[float, ...]:
    return tuple(v for t, box in samples for v in (t, *box))


def _covers(outer: tuple[float, ...], inner: tuple[float, ...]) -> bool:
    return (
        outer[0] <= inner[0]
        and outer[1] <= inner[1]
        and outer[2] >= inner[2]
        and outer[3] >= inner[3]
    )


def test_faces_of_one_track_number_are_one_track_and_an_untracked_face_stands_alone() -> None:
    faces = [
        FaceBox(2.0, (0.2, 0.2, 0.3, 0.3), face_key=11, track_no=4),
        FaceBox(0.0, (0.1, 0.2, 0.2, 0.3), face_key=10, track_no=4),
        FaceBox(0.0, (0.6, 0.6, 0.7, 0.7), face_key=12, track_no=None),
    ]
    tracks = face_tracks(faces)
    by_key = {t.key: t for t in tracks}
    assert [s.t_s for s in by_key['face_track:4'].samples] == [0.0, 2.0]
    assert len(by_key['face:12'].samples) == 1


def test_a_face_moving_in_a_line_between_two_samples_stays_inside_its_span() -> None:
    track = TrackSamples(
        'face',
        'face_track:1',
        (
            *face_tracks([FaceBox(0.0, (0.10, 0.40, 0.20, 0.50), 1, 1)])[0].samples,
            *face_tracks([FaceBox(2.0, (0.50, 0.40, 0.60, 0.50), 2, 1)])[0].samples,
        ),
    )
    spans = display_spans([track], [0.0, 2.0, 4.0], 2.0, STYLES)
    first = spans[0]
    assert (first.t0_s, first.t1_s) == (0.0, 2.0)
    for t in (0.0, 0.5, 1.0, 1.5, 2.0):
        x = 0.10 + 0.40 * t / 2.0
        assert _covers(first.box, (x, 0.40, x + 0.10, 0.50)), t
    assert first.style == 'blur'


def test_a_face_missing_on_the_next_sample_is_its_own_box_grown_by_a_quarter() -> None:
    track = face_tracks([FaceBox(0.0, (0.40, 0.40, 0.60, 0.60), 1, 1)])[0]
    (span,) = display_spans([track], [0.0, 2.0], 2.0, STYLES)
    assert span.box == pytest.approx((0.35, 0.35, 0.65, 0.65))
    assert (span.t0_s, span.t1_s) == (0.0, 2.0)


def test_the_last_sample_holds_for_one_interval() -> None:
    track = face_tracks([FaceBox(4.0, (0.4, 0.4, 0.6, 0.6), 1, 1)])[0]
    (span,) = display_spans([track], [0.0, 2.0, 4.0], 2.0, STYLES)
    assert (span.t0_s, span.t1_s) == (4.0, 6.0)


def test_a_subject_whose_action_is_show_is_not_in_the_styles_and_makes_no_span() -> None:
    track = face_tracks([FaceBox(0.0, (0.4, 0.4, 0.6, 0.6), 1, 1)])[0]
    plate_only: dict[Kind, Style] = {'plate': 'blur'}
    assert display_spans([track], [0.0], 2.0, plate_only) == []


def test_paging_by_from_s_keeps_the_samples_inside_the_page_only() -> None:
    faces = [FaceBox(float(t), (0.4, 0.4, 0.6, 0.6), t, 1) for t in (0, 2, 4, 6)]
    track = face_tracks(faces)[0]
    spans = display_spans([track], [0.0, 2.0, 4.0, 6.0], 2.0, STYLES, from_s=2.0, until_s=6.0)
    assert [s.t0_s for s in spans] == [2.0, 4.0]


def test_a_plate_found_on_the_best_still_is_mapped_inside_each_samples_vehicle_box() -> None:
    best = BestStill(vehicle_box=(0.2, 0.2, 0.6, 0.6), plate_boxes=((0.3, 0.5, 0.4, 0.55),))
    track = VehicleTrack(3, _flat((0.0, (0.2, 0.2, 0.6, 0.6)), (2.0, (0.4, 0.2, 0.8, 0.6))), best)
    (mapped,) = vehicle_tracks([track], FRAME, FLOOR)
    assert mapped.kind == 'plate'
    assert not mapped.whole_vehicle
    first, second = mapped.samples
    assert first.box == pytest.approx((0.3, 0.5, 0.4, 0.55))
    # the vehicle moved 0.2 right: so did the plate
    assert second.box == pytest.approx((0.5, 0.5, 0.6, 0.55))


def test_a_small_vehicle_is_covered_whole() -> None:
    best = BestStill(vehicle_box=(0.2, 0.2, 0.3, 0.3), plate_boxes=())
    track = VehicleTrack(1, _flat((0.0, (0.2, 0.2, 0.3, 0.3))), best)
    (covered,) = vehicle_tracks([track], FRAME, FLOOR)
    assert covered.whole_vehicle
    assert covered.samples[0].box == (0.2, 0.2, 0.3, 0.3)


def test_a_vehicle_searched_at_full_size_with_no_plate_is_not_covered() -> None:
    best = BestStill(vehicle_box=(0.1, 0.1, 0.9, 0.9), plate_boxes=())
    track = VehicleTrack(1, _flat((0.0, (0.1, 0.1, 0.9, 0.9))), best)
    assert vehicle_tracks([track], FRAME, FLOOR) == []


def test_a_vehicle_with_no_best_still_or_no_frame_size_is_covered_whole() -> None:
    samples = _flat((0.0, (0.1, 0.1, 0.9, 0.9)))
    assert vehicle_tracks([VehicleTrack(1, samples, None)], FRAME, FLOOR)[0].whole_vehicle
    big = BestStill((0.1, 0.1, 0.9, 0.9), ())
    assert vehicle_tracks([VehicleTrack(1, samples, big)], None, FLOOR)[0].whole_vehicle


def test_a_track_with_no_kept_sample_boxes_is_reported_not_guessed() -> None:
    track = VehicleTrack(1, None, None)
    assert has_no_samples([track])
    assert vehicle_tracks([track], FRAME, FLOOR) == []
    assert not has_no_samples([VehicleTrack(2, (), None)])


def test_boxes_on_one_frame_use_the_sample_at_that_time_and_the_margin_of_the_kind() -> None:
    best = BestStill((0.2, 0.2, 0.6, 0.6), ((0.3, 0.5, 0.4, 0.55),))
    vehicle = VehicleTrack(3, _flat((0.0, (0.2, 0.2, 0.6, 0.6)), (2.0, (0.4, 0.2, 0.8, 0.6))), best)
    tracks = track_samples(
        [FaceBox(2.0, (0.1, 0.1, 0.2, 0.2), 1, 1)], [vehicle], frame_px=FRAME, search_min_px=FLOOR
    )
    found = boxes_at(tracks, 2.0, STYLES)
    assert [(k, s) for k, s, _ in found] == [('face', 'blur'), ('plate', 'cover')]
    assert found[1][2] == pytest.approx(grown((0.5, 0.5, 0.6, 0.55), 2.0))
    assert boxes_at(tracks, 1.0, STYLES) == []


def test_a_box_wholly_outside_the_frame_covers_nothing() -> None:
    assert grown((1.2, 0.4, 1.4, 0.6), 1.2) is None


def test_actions_draw_as_blur_or_cover_and_show_draws_nothing() -> None:
    assert (style_of('show'), style_of('blur'), style_of('hide')) == (None, 'blur', 'cover')
