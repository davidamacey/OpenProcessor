"""Thinning, the location policy, segments and GPX parsing of ``src/domain/gps_track.py``."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from itertools import pairwise

import pytest

from src.core.upload_limits import GPX_MAX_BYTES
from src.domain.gps_track import (
    MAX_SEGMENTS,
    SEGMENT_MAX_POINTS,
    GpxRefusedError,
    TrackFix,
    apply_track_policy,
    cut_segments,
    parse_gpx,
    summarise,
    thin_per_second,
)


START = datetime(2023, 10, 10, 12, 0, tzinfo=UTC)


def _fix(seconds: float, lat: float = 48.0, lon: float = 11.0, **kw: float | None) -> TrackFix:
    return TrackFix(t_utc=START + timedelta(seconds=seconds), lat=lat, lon=lon, **kw)


def test_thinning_keeps_the_first_fix_of_each_second_and_the_last() -> None:
    fixes = [_fix(s, t_media_s=s) for s in (0.0, 0.3, 0.9, 1.0, 1.5, 2.2, 2.9)]
    kept = thin_per_second(fixes)
    assert [(f.t_utc - START).total_seconds() for f in kept] == [0.0, 1.0, 2.2, 2.9]
    assert [f.t_media_s for f in kept] == [0.0, 1.0, 2.2, 2.9], (
        'a kept fix keeps its own media time'
    )
    assert thin_per_second([]) == []
    assert len(thin_per_second([_fix(5)])) == 1


def test_policy_drop_stores_nothing_and_store_keeps_everything() -> None:
    fixes = [_fix(s, alt_m=3.0) for s in range(100)]
    assert apply_track_policy(fixes, 'drop') == []
    assert apply_track_policy(fixes, 'store') == fixes


def test_policy_store_coarse_is_one_fix_per_30_seconds_rounded_without_the_extras() -> None:
    fixes = [
        _fix(s, 48.123456, 11.987654, alt_m=500.0, speed_mps=3.0, heading_deg=90.0, t_media_s=s)
        for s in range(100)
    ]
    kept = apply_track_policy(fixes, 'store_coarse')
    gaps = [(b.t_utc - a.t_utc).total_seconds() for a, b in pairwise(kept)]
    assert all(g <= 30 for g in gaps)
    assert len(kept) < 8
    assert {(f.lat, f.lon) for f in kept} == {(48.12, 11.99)}
    assert all(f.alt_m is None and f.speed_mps is None and f.heading_deg is None for f in kept)
    assert kept[0].t_media_s == 0.0
    assert apply_track_policy([_fix(0, 0.001, 0.002)], 'store_coarse') == []


def test_an_unknown_policy_fails_closed() -> None:
    with pytest.raises(ValueError, match='location_policy'):
        apply_track_policy([_fix(0)], 'everything')


def test_segments_hold_3600_points_and_more_than_50_are_refused() -> None:
    fixes = [_fix(s) for s in range(SEGMENT_MAX_POINTS + 1)]
    assert [len(s) for s in cut_segments(fixes)] == [SEGMENT_MAX_POINTS, 1]
    assert cut_segments([]) == []
    with pytest.raises(GpxRefusedError, match='segments'):
        cut_segments([_fix(0)] * (MAX_SEGMENTS * SEGMENT_MAX_POINTS + 1))


def test_a_summary_has_the_span_the_box_and_a_bounded_line() -> None:
    fixes = [_fix(s, lat=10 + s / 1000, lon=20 - s / 1000) for s in range(2_000)]
    got = summarise(fixes)
    assert (got.start_utc, got.end_utc, got.n_points) == (fixes[0].t_utc, fixes[-1].t_utc, 2_000)
    assert got.bbox == (20 - 1.999, 10.0, 20.0, 10 + 1.999)
    coordinates = got.simplified['coordinates']
    assert isinstance(coordinates, list)
    assert len(coordinates) <= 501
    assert coordinates[0] == [20.0, 10.0]
    assert coordinates[-1] == [fixes[-1].lon, fixes[-1].lat]
    with pytest.raises(ValueError, match='at least one'):
        summarise([])


GPX = b"""<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="Garmin Edge" xmlns="http://www.topografix.com/GPX/1/1">
 <trk><name>Ride</name>
  <trkseg>
   <trkpt lat="38.72" lon="-9.14"><ele>20</ele><time>2019-06-14T08:00:00Z</time></trkpt>
   <trkpt lat="38.7201" lon="-9.1401"><ele>21</ele><time>2019-06-14T08:00:05Z</time></trkpt>
   <trkpt lat="0" lon="0"><time>2019-06-14T08:00:06Z</time></trkpt>
   <trkpt lat="38.7202" lon="-9.1402"></trkpt>
  </trkseg>
  <trkseg>
   <trkpt lat="38.8" lon="-9.2"><time>2019-06-14T09:00:00+01:00</time></trkpt>
  </trkseg>
 </trk>
</gpx>
"""


def test_a_file_over_the_limit_and_a_file_with_an_entity_are_refused_before_parsing() -> None:
    with pytest.raises(GpxRefusedError, match='at most'):
        parse_gpx(b'x' * (GPX_MAX_BYTES + 1), max_bytes=GPX_MAX_BYTES)
    bomb = b'<?xml version="1.0"?><!DOCTYPE gpx [<!ENTITY a "aaaa">]><gpx>&a;</gpx>'
    with pytest.raises(GpxRefusedError, match='DTD'):
        parse_gpx(bomb, max_bytes=GPX_MAX_BYTES)
    with pytest.raises(GpxRefusedError, match='DTD'):
        parse_gpx(b'<!DOCTYPE gpx><gpx/>', max_bytes=GPX_MAX_BYTES)
    with pytest.raises(GpxRefusedError, match='UTF-8'):
        parse_gpx('<gpx/>'.encode('utf-16'), max_bytes=GPX_MAX_BYTES)


def test_segments_become_rows_and_bad_points_are_dropped() -> None:
    pytest.importorskip('gpxpy')
    creator, segments = parse_gpx(GPX, max_bytes=GPX_MAX_BYTES)
    assert creator == 'Garmin Edge'
    assert [len(s) for s in segments] == [2, 1], 'the (0,0) point and the point without time go'
    first = segments[0][0]
    assert (first.lat, first.lon, first.alt_m) == (38.72, -9.14, 20.0)
    assert first.t_utc == datetime(2019, 6, 14, 8, 0, tzinfo=UTC)
    assert segments[1][0].t_utc == datetime(2019, 6, 14, 8, 0, tzinfo=UTC), (
        'a zone is converted to UTC'
    )


def test_something_that_is_not_gpx_is_refused() -> None:
    pytest.importorskip('gpxpy')
    with pytest.raises(GpxRefusedError, match='not a GPX'):
        parse_gpx(b'<html></html>', max_bytes=GPX_MAX_BYTES)
