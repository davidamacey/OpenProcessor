"""The library map draws the GPS tracks as lines and a video with a track as a marker.

``GET {L}/map/routes`` serves the stored simplified lines of the tracks in view (a video's own and a GPX
file's) as one GeoJSON FeatureCollection; a video's track adds a Point at its first position that opens the
video. The reads are replaced by recorders, so the rules are proved without a database; the statement's plan is
``tests/db/test_library_tracks_plans.py`` (pending the wave run).
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any, cast

import pytest

from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import library_track_reads
from src.domain.geo_box import GeoBox
from src.schemas.curation.map import LibraryMapRoutesQuery
from src.services.library import map as library_map


PROJECT = uuid.uuid4()
LINE = {'type': 'LineString', 'coordinates': [[8.1, 46.0], [8.5, 46.4], [8.9, 46.8]]}
VIDEO = '0f0f0f0f-0f0f-4f0f-8f0f-0f0f0f0f0f0f'


def _row(n: int, *, video: str | None = None) -> dict[str, Any]:
    start = dt.datetime(2016, 6, 1, 10, 0, tzinfo=dt.UTC) + dt.timedelta(hours=n)
    return {
        'track_id': uuid.UUID(int=n + 1),
        'source_kind': 'video_embedded' if video else 'gpx_file',
        'device': None,
        'file_name': f'f{n}',
        'start_utc': start,
        'end_utc': start + dt.timedelta(minutes=5),
        'n_points': 3,
        'min_lon': 8.1,
        'min_lat': 46.0,
        'max_lon': 8.9,
        'max_lat': 46.8,
        'image_id': None if video is None else uuid.UUID(video),
        'simplified': LINE,
    }


class _NoTx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *exc: object) -> None:
        return None


class _View:
    tracks = ('hidden-clause',)
    params = {'hidden': 1}


def _world(
    monkeypatch: pytest.MonkeyPatch, rows: list[dict[str, Any]], *, policy: str = 'store'
) -> list[dict[str, Any]]:
    asked: list[dict[str, Any]] = []

    async def scope(*_a: Any) -> LibraryScope:
        return LibraryScope(project_id=PROJECT, location_policy=policy)

    async def view(*_a: Any) -> _View:
        return _View()

    async def map_routes(_s: Any, _p: Any, **kw: Any) -> list[dict[str, Any]]:
        asked.append(kw)
        return rows[: kw['limit']]

    monkeypatch.setattr(library_map, 'project_tx', lambda *_a: _NoTx())
    monkeypatch.setattr(library_map.query, 'library_scope', scope)
    monkeypatch.setattr(library_map, 'view_filter', view)
    monkeypatch.setattr(library_track_reads, 'map_routes', map_routes, raising=False)
    return asked


async def _routes(**query: Any) -> Any:
    return await library_map.library_map_routes(
        cast('Any', None), PROJECT, LibraryMapRoutesQuery(**query), box=None
    )


@pytest.mark.asyncio
async def test_a_gpx_track_is_one_line_and_a_video_track_is_a_line_and_a_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _world(monkeypatch, [_row(0), _row(1, video=VIDEO)])

    got = await _routes()

    kinds = [(f.properties.kind, f.geometry.type) for f in got.features]
    assert kinds == [('track', 'LineString'), ('track', 'LineString'), ('video', 'Point')]
    marker = got.features[2]
    assert marker.geometry.coordinates == (8.1, 46.0)  # the first position of the line
    assert marker.properties.image_id == uuid.UUID(VIDEO).hex  # the wire id is the hex form
    assert got.features[0].properties.image_id is None
    assert got.truncated is False


@pytest.mark.asyncio
async def test_more_than_the_cap_is_cut_and_said_so(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _world(monkeypatch, [_row(n) for n in range(library_map.ROUTES_MAX + 1)])

    got = await _routes()

    assert asked[0]['limit'] == library_map.ROUTES_MAX + 1
    assert got.truncated is True
    assert len(got.features) == library_map.ROUTES_MAX


@pytest.mark.asyncio
async def test_the_exclusion_view_the_box_and_the_range_reach_the_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _world(monkeypatch, [])
    box = GeoBox(west=8.0, south=46.0, east=9.0, north=47.0)

    await library_map.library_map_routes(
        cast('Any', None),
        PROJECT,
        LibraryMapRoutesQuery(**{'from': '2016-06-01', 'to': '2016-06-30'}),
        box=box,
    )

    [kw] = asked
    assert kw['box'] == box
    assert kw['view'] == ('hidden-clause',)
    assert kw['view_params'] == {'hidden': 1}
    assert kw['time_from'] == dt.datetime(2016, 6, 1, tzinfo=dt.UTC)
    assert kw['time_to'].date() == dt.date(2016, 6, 30)


@pytest.mark.asyncio
async def test_under_drop_nothing_is_served_and_the_tracks_are_not_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _world(monkeypatch, [_row(0)], policy='drop')

    got = await _routes()

    assert got.features == []
    assert asked == []


@pytest.mark.asyncio
async def test_a_bad_date_is_a_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _world(monkeypatch, [])
    with pytest.raises(ValueError, match='Invalid isoformat'):
        await _routes(**{'from': 'not-a-date'})


def test_a_box_across_the_antimeridian_meets_a_track_at_either_edge() -> None:
    plain, plain_params = library_track_reads._meets_box(
        GeoBox(west=-10, south=1, east=20, north=2)
    )
    across, across_params = library_track_reads._meets_box(
        GeoBox(west=170, south=1, east=-170, north=2)
    )

    assert 't.max_lon >= :west AND t.min_lon <= :east' in plain
    assert '(t.max_lon >= :west OR t.min_lon <= :east)' in across
    assert 't.max_lat >= :south AND t.min_lat <= :north' in across
    assert across_params == {'west': 170, 'south': 1, 'east': -170, 'north': 2}
    assert library_track_reads._meets_box(None) == ('', {})
    assert plain_params['east'] == 20
