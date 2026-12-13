"""Geotagging from a stored track: ExifTool's limits, the camera offset, untouched positions."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from typing import Any

import psycopg
import pytest
from _metadata_world import Shot, state, world
from sqlalchemy import event

from src.db.params import chunked
from src.db.repos import library_metadata
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.library_metadata import GeotagRequest
from src.services.library.metadata import geotag
from src.services.record import human


T0 = dt.datetime(2019, 6, 14, 17, 0, 0, tzinfo=dt.UTC).replace(tzinfo=None)


def fix(seconds: float, lat: float, lon: float, alt: float | None = None) -> geotag.Fix:
    return geotag.Fix(T0 + dt.timedelta(seconds=seconds), lat, lon, alt)


def test_the_limits_are_exiftools_documented_defaults() -> None:
    assert geotag.GEO_MAX_INT_SECS == 1800
    assert geotag.GEO_MAX_EXT_SECS == 1800


def test_fixes_within_the_interpolation_limit_give_a_linear_position() -> None:
    found = geotag.position_at(
        T0 + dt.timedelta(seconds=100),
        fix(0, 10.0, 20.0, 100.0),
        fix(400, 12.0, 24.0, 200.0),
    )
    assert found == (10.5, 21.0, 125.0)


def test_fixes_further_apart_than_the_limit_give_the_nearest_fix_within_the_extrapolation_limit() -> (
    None
):
    before, after = fix(0, 10.0, 20.0), fix(5000, 12.0, 22.0)
    assert geotag.position_at(T0 + dt.timedelta(seconds=1000), before, after) == (10.0, 20.0, None)
    assert geotag.position_at(T0 + dt.timedelta(seconds=4000), before, after) == (12.0, 22.0, None)
    assert geotag.position_at(T0 + dt.timedelta(seconds=2500), before, after) is None


def test_outside_the_track_only_the_extrapolation_limit_counts() -> None:
    last = fix(0, 10.0, 20.0)
    assert geotag.position_at(T0 + dt.timedelta(seconds=1800), last, None) == (10.0, 20.0, None)
    assert geotag.position_at(T0 + dt.timedelta(seconds=1801), last, None) is None
    assert geotag.position_at(T0, None, None) is None


def test_a_time_on_a_fix_is_that_fix() -> None:
    on = fix(60, 11.0, 21.0)
    assert geotag.position_at(on.t, on, on) == (11.0, 21.0, None)


def _track(
    pg: Any,
    project: uuid.UUID,
    points: list[tuple[dt.datetime, float, float]],
    source_kind: str = 'gpx_file',
) -> str:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        track_id = uuid.uuid4()
        key = conn.execute(
            """INSERT INTO media_tracks (project_id, track_id, source_kind, file_name, start_utc,
               end_utc, n_points, min_lat, min_lon, max_lat, max_lon, simplified, policy_applied)
               VALUES (%s, %s, %s, 't.gpx', %s, %s, %s, 0, 0, 0, 0, '[]'::jsonb, 'store')
               RETURNING track_key""",
            (project, track_id, source_kind, points[0][0], points[-1][0], len(points)),
        ).fetchone()
        assert key is not None
        for seq, (t, lat, lon) in enumerate(points):
            conn.execute(
                'INSERT INTO media_track_points (track_key, project_id, seq, t_utc, lat, lon) '
                'VALUES (%s, %s, %s, %s, %s, %s)',
                (key[0], project, seq, t.replace(tzinfo=dt.UTC), lat, lon),
            )
    return str(track_id)


def _points() -> list[tuple[dt.datetime, float, float]]:
    base = dt.datetime(2019, 6, 14, 17, 20, 0, tzinfo=dt.UTC).replace(tzinfo=None)
    return [(base, 10.0, 20.0), (base + dt.timedelta(seconds=250), 12.0, 22.0)]


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.parametrize('source_kind', ['gpx_file', 'gpx_upload'])
def test_a_gpx_track_of_either_source_covers_a_photo_taken_inside_it(pg, source_kind: str) -> None:
    async def scenario() -> str | None:
        w = await world(pg, f'cov-{source_kind[4:]}', [Shot()])
        track = _track(pg, w.project, _points(), source_kind)
        with w.bound():
            async with async_session_factory()() as session, project_tx(session, w.project):
                moment = T0 + dt.timedelta(minutes=22)
                inside = await library_metadata.covering_track_id(session, w.project, moment)
                outside = await library_metadata.covering_track_id(
                    session, w.project, T0 + dt.timedelta(hours=3)
                )
        assert outside is None
        assert inside == track
        return inside

    asyncio.run(scenario())


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_geotag_places_unplaced_photos_and_leaves_a_placed_one(pg) -> None:
    async def scenario() -> Any:
        # 17:22:05 UTC is in the middle of the track; the second photo already has a position
        w = await world(
            pg, 'geo', [Shot(), Shot(lat=5.0, lon=6.0), Shot(local='2019-06-14T18:23:05')]
        )
        track = _track(pg, w.project, _points())
        with w.bound():
            async with async_session_factory()() as session:
                dry = await geotag.run_geotag(
                    session, w.project, track, GeotagRequest(dry_run=True)
                )
            before = [state(pg, k)['lat'] for k in w.keys]
            async with async_session_factory()() as session:
                done = await geotag.run_geotag(session, w.project, track, GeotagRequest())
            # the camera clock ran an hour early: 17:23:05 plus -60 min is off the track
            async with async_session_factory()() as session:
                shifted = await geotag.run_geotag(
                    session, w.project, track, GeotagRequest(camera_offset_minutes=-60)
                )
        return w, dry, before, done, shifted

    w, dry, before, done, shifted = asyncio.run(scenario())
    assert dry.dry_run
    assert dry.op_id is None
    assert dry.n_media == 2
    assert before == [None, 5.0, None]
    assert done.n_media == 2
    assert done.op_id is not None
    first = state(pg, w.keys[0])
    assert (first['lat'], first['lon'], first['location_source']) == (11.0, 21.0, 'gpx')
    assert state(pg, w.keys[1])['lat'] == 5.0
    assert shifted.n_media == 0


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_the_camera_offset_moves_the_time_that_is_looked_up(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'geoofs', [Shot(local='2019-06-14T18:22:05')])
        track = _track(pg, w.project, _points())
        with w.bound():
            async with async_session_factory()() as session:
                miss = await geotag.run_geotag(
                    session,
                    w.project,
                    track,
                    GeotagRequest(dry_run=True, camera_offset_minutes=120),
                )
            async with async_session_factory()() as session:
                hit = await geotag.run_geotag(
                    session, w.project, track, GeotagRequest(dry_run=True, camera_offset_minutes=0)
                )
        return miss, hit

    miss, hit = asyncio.run(scenario())
    # taken 18:22:05 local at +01:00 is 17:22:05 UTC: on the track at offset 0, 2 h off at +120
    assert (hit.n_media, miss.n_media) == (1, 0)


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_one_statement_reads_the_fixes_of_a_chunk(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'geostmt', [Shot()] * (human.CHUNK + 1))
        track = _track(pg, w.project, _points())
        statements: list[str] = []
        async with async_session_factory()() as session:
            engine = session.get_bind().engine
            event.listen(
                engine,
                'before_cursor_execute',
                lambda _c, _cur, stmt, *_a: statements.append(stmt),
            )
        with w.bound():
            async with async_session_factory()() as session, project_tx(session, w.project):
                from src.db.repos import library_metadata as repo

                span = await repo.track_span(session, w.project, uuid.UUID(track))
                assert span is not None
                for page in chunked(sorted(set(w.keys)), 1, cap=human.CHUNK):
                    await geotag._load(session, span.track_key, 0, 'store', page)
        return [s for s in statements if 'media_track_points' in s]

    reads = asyncio.run(scenario())
    assert len(reads) == 2


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_a_track_of_another_project_is_a_404_and_its_photos_are_untouched(pg) -> None:
    from src.core.exceptions import RequestRejectedError

    async def scenario() -> Any:
        mine = await world(pg, 'geomine', [Shot()])
        theirs = await world(pg, 'geotheirs', [Shot()])
        track = _track(pg, theirs.project, _points())
        with mine.bound():
            async with async_session_factory()() as session:
                with pytest.raises(RequestRejectedError) as refused:
                    await geotag.run_geotag(session, mine.project, track, GeotagRequest())
                with pytest.raises(RequestRejectedError) as garbage:
                    await geotag.run_geotag(session, mine.project, 'not-a-uuid', GeotagRequest())
        return mine, refused.value, garbage.value

    mine, refused, garbage = asyncio.run(scenario())
    assert (refused.status_code, garbage.status_code) == (404, 404)
    assert state(pg, mine.keys[0])['lat'] is None
