"""A GPS track on a video's own timeline: how stored points get a media time, where a track breaks, what is
kept around the video, how it thins, and which covering GPX track wins (INTERFACE 15.3).

Sample times: ExifTool's QuickTime ``SampleTime`` (https://exiftool.org/TagNames/QuickTime.html).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace

import pytest

from src.domain.video_track_time import (
    GPX_POINT_MARGIN_S,
    VIDEO_TRACK_MAX_POINTS,
    VIDEO_TRACK_MIN_GAP_S,
    StoredPoint,
    TimedPoint,
    best_covering,
    clip_to_video,
    combine_alignment,
    covered_span,
    gap_threshold,
    gpx_point_estimate,
    gpx_point_range,
    media_times,
    split_segments,
    stride_for,
    thin,
)


START = dt.datetime(2023, 10, 10, 12, 0, tzinfo=dt.UTC)


def _stored(
    seconds: list[float], *, sample: bool = True, offset_s: float = 0.0
) -> list[StoredPoint]:
    return [
        StoredPoint(
            seq=i,
            t_utc=START + dt.timedelta(seconds=t + offset_s),
            lat=38.7 + i * 1e-5,
            lon=-9.1,
            alt_m=None,
            speed_mps=None,
            heading_deg=None,
            t_media_s=t if sample else None,
        )
        for i, t in enumerate(seconds)
    ]


def _timed(seconds: list[float]) -> list[TimedPoint]:
    return [TimedPoint(t, 38.7, -9.1, None, None, None) for t in seconds]


def _times(segments: list[list[TimedPoint]]) -> list[list[float]]:
    return [[p.t_s for p in s] for s in segments]


# --- media_times -------------------------------------------------------------------------------


def test_sample_time_is_used_even_when_the_start_is_wrong_by_an_hour() -> None:
    wrong_start = START + dt.timedelta(hours=1)
    alignment, points = media_times(_stored([2.0, 3.0, 4.0]), wrong_start)
    assert alignment == 'sample_time'
    assert [p.t_s for p in points] == [2.0, 3.0, 4.0]


def test_utc_subtracts_the_start_when_there_are_no_sample_times() -> None:
    alignment, points = media_times(_stored([0.0, 1.0, 2.5], sample=False, offset_s=5.0), START)
    assert alignment == 'utc'
    assert [p.t_s for p in points] == [5.0, 6.0, 7.5]


def test_a_row_with_a_missing_sample_time_falls_back_to_utc_for_the_whole_row() -> None:
    points = _stored([0.0, 1.0, 2.0])
    points[1] = replace(points[1], t_media_s=None)
    alignment, timed = media_times(points, START)
    assert alignment == 'utc'
    assert [p.t_s for p in timed] == [0.0, 1.0, 2.0]


def test_no_start_and_no_sample_times_is_no_time() -> None:
    assert media_times(_stored([0.0, 1.0], sample=False), None) == ('none', [])
    assert media_times([], START) == ('none', [])


@pytest.mark.parametrize(
    ('rows', 'expected'),
    [
        (['sample_time', 'sample_time'], 'sample_time'),
        (['sample_time', 'utc'], 'utc'),
        (['utc'], 'utc'),
        (['none', 'sample_time'], 'sample_time'),
        (['none'], 'none'),
        ([], 'none'),
    ],
)
def test_the_alignment_of_several_rows(rows: list[str], expected: str) -> None:
    assert combine_alignment(rows) == expected  # type: ignore[arg-type]


# --- gaps and segments -----------------------------------------------------------------------


def test_a_one_hertz_row_splits_at_15_seconds_but_not_at_9() -> None:
    row = [*range(10), *range(25, 35)]
    assert _times(split_segments(_timed([float(t) for t in row]))) == [
        [float(t) for t in range(10)],
        [float(t) for t in range(25, 35)],
    ]
    nine = [*range(10), *range(18, 28)]
    assert len(split_segments(_timed([float(t) for t in nine]))) == 1


def test_a_five_minute_hole_in_a_one_hertz_row_splits() -> None:
    row = [float(t) for t in [*range(60), *range(360, 420)]]
    assert [len(s) for s in split_segments(_timed(row))] == [60, 60]


def test_a_coarse_row_at_30_second_spacing_is_one_segment() -> None:
    row = [float(t) for t in range(0, 600, 30)]
    assert gap_threshold(row) == 90.0
    assert len(split_segments(_timed(row))) == 1


def test_a_gpx_row_at_20_seconds_splits_only_at_its_three_minute_hole() -> None:
    row = [float(t) for t in [*range(0, 200, 20), *range(380, 600, 20)]]
    segments = split_segments(_timed(row))
    assert [(s[0].t_s, s[-1].t_s) for s in segments] == [(0.0, 180.0), (380.0, 580.0)]


def test_the_threshold_is_at_least_the_minimum() -> None:
    assert gap_threshold([0.0, 1.0, 2.0]) == VIDEO_TRACK_MIN_GAP_S
    assert gap_threshold([0.0]) == VIDEO_TRACK_MIN_GAP_S
    assert gap_threshold([]) == VIDEO_TRACK_MIN_GAP_S


def test_a_row_split_gives_no_empty_segment() -> None:
    assert split_segments([]) == []
    assert _times(split_segments(_timed([4.0]))) == [[4.0]]


# --- clip, covered ---------------------------------------------------------------------------


def test_one_point_before_zero_and_one_after_the_end_are_kept_others_dropped() -> None:
    segment = _timed([-30.0, -20.0, -10.0, 0.0, 5.0, 10.0, 20.0, 30.0])
    assert _times(clip_to_video([segment], 10.0)) == [[-10.0, 0.0, 5.0, 10.0, 20.0]]


def test_a_segment_with_no_point_in_range_is_dropped_unless_it_spans_the_video() -> None:
    before = _timed([-50.0, -40.0])
    spanning = _timed([-5.0, 50.0])
    assert clip_to_video([before], 10.0) == []
    assert _times(clip_to_video([before, spanning], 10.0)) == [[-5.0, 50.0]]


def test_an_unknown_duration_keeps_everything_from_zero_on() -> None:
    assert _times(clip_to_video([_timed([-9.0, -1.0, 2.0, 90000.0])], None)) == [
        [-1.0, 2.0, 90000.0]
    ]


def test_a_track_with_no_point_in_range_is_outside() -> None:
    assert clip_to_video([_timed([-9.0, -8.0]), _timed([100.0, 101.0])], 10.0) == []


def test_the_covered_span_is_the_served_points_inside_the_video() -> None:
    clipped = clip_to_video([_timed([-5.0, 2.0, 3.0, 4.0, 40.0])], 10.0)
    assert covered_span(clipped, 10.0) == (0.0, 10.0)
    inside = clip_to_video([_timed([-5.0, 3.0, 4.0, 5.0])], 10.0)
    assert covered_span(inside, 10.0) == (0.0, 5.0)
    assert covered_span([], 10.0) is None


def test_a_gpx_track_over_thirty_percent_of_the_video_gives_that_span() -> None:
    # the track runs from 30 s to 60 s of a 100 s video; one hole of its own in the middle is one segment
    row = _timed([float(t) for t in range(30, 61)])
    clipped = clip_to_video(split_segments(row), 100.0)
    assert covered_span(clipped, 100.0) == (30.0, 60.0)


# --- thin ------------------------------------------------------------------------------------


def test_a_four_hour_one_hertz_track_thins_to_the_bound_keeping_first_and_last() -> None:
    row = _timed([float(t) for t in range(14_400)])
    thinned, was_thinned = thin([row])
    assert was_thinned
    assert sum(len(s) for s in thinned) <= VIDEO_TRACK_MAX_POINTS
    assert thinned[0][0].t_s == 0.0
    assert thinned[0][-1].t_s == 14_399.0


def test_a_track_within_the_bound_is_not_thinned() -> None:
    segments = [_timed([float(t) for t in range(100)])]
    assert thin(segments) == (segments, False)


def test_every_segment_keeps_its_first_and_last_point() -> None:
    rows = [_timed([float(t) for t in range(i * 10_000, i * 10_000 + 5_000)]) for i in range(3)]
    thinned, was_thinned = thin(rows, 3_000)
    assert was_thinned
    assert sum(len(s) for s in thinned) <= 3_000
    for before, after in zip(rows, thinned, strict=True):
        assert (after[0], after[-1]) == (before[0], before[-1])


def test_thinning_ends_with_more_segments_than_the_bound_can_hold() -> None:
    rows = [_timed([float(i * 100), float(i * 100 + 1), float(i * 100 + 2)]) for i in range(10)]
    thinned, was_thinned = thin(rows, 8)
    assert was_thinned
    assert sum(len(s) for s in thinned) <= 8


# --- the SQL bounds --------------------------------------------------------------------------


def test_the_stride_keeps_the_estimate_within_the_bound() -> None:
    assert stride_for(100) == 1
    assert stride_for(VIDEO_TRACK_MAX_POINTS) == 1
    assert stride_for(VIDEO_TRACK_MAX_POINTS + 1) == 2
    assert stride_for(14_400) == 2
    assert stride_for(0) == 1


def test_a_gpx_track_is_estimated_at_one_point_a_second_with_a_margin() -> None:
    assert gpx_point_estimate(90.2) == 91 + 120
    assert gpx_point_estimate(None) == VIDEO_TRACK_MAX_POINTS


def test_a_gpx_range_is_the_video_with_a_margin() -> None:
    end = START + dt.timedelta(seconds=100)
    low, high = gpx_point_range(START, end)
    assert START - low == dt.timedelta(seconds=GPX_POINT_MARGIN_S)
    assert high - end == dt.timedelta(seconds=GPX_POINT_MARGIN_S)


# --- best_covering ---------------------------------------------------------------------------


def _span(start_s: float, end_s: float) -> tuple[dt.datetime, dt.datetime]:
    return START + dt.timedelta(seconds=start_s), START + dt.timedelta(seconds=end_s)


def test_of_two_covering_tracks_the_larger_overlap_wins() -> None:
    video = (START + dt.timedelta(seconds=100), START + dt.timedelta(seconds=200))
    spans = [_span(150, 400), _span(-500, 190), _span(0, 120)]
    assert best_covering(spans, *video) == 1


def test_a_tie_goes_to_the_first_listed_and_no_span_is_none() -> None:
    video = (START, START + dt.timedelta(seconds=100))
    assert best_covering([_span(0, 100), _span(-5, 105)], *video) == 0
    assert best_covering([], *video) is None
