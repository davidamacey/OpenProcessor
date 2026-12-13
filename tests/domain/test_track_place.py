"""Time and place of a video's object tracks (plan 15 section 4.4, step 1; ``src/domain/track_place.py``)."""

from __future__ import annotations

import datetime as dt
import math

import pytest

from src.domain.library_events import EARTH_RADIUS_KM
from src.domain.track_place import TrackSpan, path_between, place_track, position_at, utc_at
from src.domain.video_track_time import TimedPoint


START = dt.datetime(2026, 6, 14, 8, 0, tzinfo=dt.UTC)
# one degree of longitude on the equator, in km, by the radius the repo's haversine uses
KM_PER_DEGREE = math.radians(1.0) * EARTH_RADIUS_KM


def _p(t_s: float, lat: float, lon: float) -> TimedPoint:
    return TimedPoint(t_s, lat, lon, None, None, None)


# two segments with a stop of the recording between 10 s and 40 s
SEGMENTS = [
    [_p(0.0, 0.0, 0.000), _p(10.0, 0.0, 0.010)],
    [_p(40.0, 0.0, 0.040), _p(50.0, 0.0, 0.050)],
]


def test_a_position_inside_a_segment_is_interpolated_between_its_neighbours() -> None:
    assert position_at(SEGMENTS, 5.0, interpolate=True) == pytest.approx((0.0, 0.005))
    assert position_at(SEGMENTS, 45.0, interpolate=True) == pytest.approx((0.0, 0.045))


def test_a_moment_in_the_gap_between_segments_has_no_position() -> None:
    assert position_at(SEGMENTS, 25.0, interpolate=True) is None


def test_a_moment_outside_every_segment_has_no_position() -> None:
    assert position_at(SEGMENTS, -1.0, interpolate=True) is None
    assert position_at(SEGMENTS, 50.5, interpolate=True) is None


def test_the_ends_of_a_segment_are_inside_it() -> None:
    assert position_at(SEGMENTS, 0.0, interpolate=True) == pytest.approx((0.0, 0.0))
    assert position_at(SEGMENTS, 50.0, interpolate=True) == pytest.approx((0.0, 0.05))


def test_no_segment_means_no_position() -> None:
    assert position_at([], 1.0, interpolate=True) is None


def test_a_coarse_segment_is_never_interpolated_the_nearest_stored_point_is_the_position() -> None:
    assert position_at(SEGMENTS, 3.0, interpolate=False) == (0.0, 0.0)
    assert position_at(SEGMENTS, 7.0, interpolate=False) == (0.0, 0.010)


def test_interpolation_takes_the_short_way_over_the_antimeridian() -> None:
    crossing = [[_p(0.0, 10.0, 179.9), _p(10.0, 10.0, -179.9)]]
    lat, lon = position_at(crossing, 5.0, interpolate=True) or (0.0, 0.0)
    assert lat == pytest.approx(10.0)
    assert abs(abs(lon) - 180.0) < 1e-6


def test_the_path_is_the_distance_along_the_points_inside_the_span() -> None:
    whole = path_between(SEGMENTS[:1], 0.0, 10.0, interpolate=True)
    assert whole == pytest.approx(0.010 * KM_PER_DEGREE * 1000.0, rel=1e-6)


def test_the_path_starts_where_the_track_started_between_two_points() -> None:
    half = path_between(SEGMENTS[:1], 5.0, 10.0, interpolate=True)
    assert half == pytest.approx(0.005 * KM_PER_DEGREE * 1000.0, rel=1e-6)


def test_the_path_across_a_gap_does_not_count_the_gap() -> None:
    both = path_between(SEGMENTS, 0.0, 50.0, interpolate=True)
    assert both == pytest.approx(0.020 * KM_PER_DEGREE * 1000.0, rel=1e-6)


def test_the_path_of_a_coarse_track_sums_the_stored_points_only() -> None:
    assert path_between(SEGMENTS[:1], 4.0, 6.0, interpolate=False) is None
    assert path_between(SEGMENTS[:1], 0.0, 10.0, interpolate=False) == pytest.approx(
        0.010 * KM_PER_DEGREE * 1000.0, rel=1e-6
    )


def test_a_span_that_touches_no_segment_has_no_path() -> None:
    assert path_between(SEGMENTS, 20.0, 30.0, interpolate=True) is None
    assert path_between([], 0.0, 5.0, interpolate=True) is None


def test_a_span_that_touches_one_point_travelled_nothing() -> None:
    assert path_between([[_p(3.0, 1.0, 2.0)]], 2.0, 4.0, interpolate=True) == 0.0


def test_time_is_the_video_start_plus_the_seconds_and_none_without_a_clock() -> None:
    assert utc_at(START, 90.0) == START + dt.timedelta(seconds=90)
    assert utc_at(None, 90.0) is None


def test_a_track_gets_its_time_its_three_positions_and_its_path() -> None:
    placed = place_track(
        TrackSpan(7, 2.0, 8.0, 5.0), SEGMENTS, video_start_utc=START, interpolate=True
    )
    assert placed.track_no == 7
    assert placed.start_utc == START + dt.timedelta(seconds=2)
    assert placed.end_utc == START + dt.timedelta(seconds=8)
    assert placed.start == pytest.approx((0.0, 0.002))
    assert placed.end == pytest.approx((0.0, 0.008))
    assert placed.best == pytest.approx((0.0, 0.005))
    assert placed.path_m == pytest.approx(0.006 * KM_PER_DEGREE * 1000.0, rel=1e-6)


def test_a_video_with_no_clock_gives_no_time_but_keeps_its_positions() -> None:
    placed = place_track(
        TrackSpan(1, 2.0, 8.0, 5.0), SEGMENTS, video_start_utc=None, interpolate=True
    )
    assert (placed.start_utc, placed.end_utc) == (None, None)
    assert placed.best == pytest.approx((0.0, 0.005))


def test_a_track_in_the_gap_has_a_time_and_no_place() -> None:
    placed = place_track(
        TrackSpan(2, 20.0, 30.0, 25.0), SEGMENTS, video_start_utc=START, interpolate=True
    )
    assert placed.start_utc is not None
    assert (placed.start, placed.end, placed.best, placed.path_m) == (None, None, None, None)


def test_a_track_whose_best_moment_is_the_only_one_with_a_position_has_only_that_one() -> None:
    placed = place_track(
        TrackSpan(3, 8.0, 30.0, 9.0), SEGMENTS, video_start_utc=START, interpolate=True
    )
    assert placed.start is not None
    assert placed.end is None
    assert placed.best is not None
