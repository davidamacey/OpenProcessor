"""The track and video routes of a library: the answers validate against the wire models, the source kind
is mapped, a video track names its video, paging is by cursor, and another project's rows are never served.

The service tests run against a real PostgreSQL (pending the wave run: needs PostgreSQL 18); the route
tests are offline.
"""

from __future__ import annotations

import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _playables import video_photo
from fastapi import HTTPException
from fastapi.routing import APIRoute

from src.db.session import async_session_factory
from src.domain.gps_track import TrackFix
from src.routers.curation import library_tracks as routes
from src.routers.curation._common import router
from src.schemas.curation.library_metadata import Track, TrackQuery, Tracks, TracksQuery, Videos
from src.schemas.curation.library_organise import PageQuery
from src.services.curation.list_cursor import CursorError
from src.services.library.metadata import tracks as service
from src.services.library.scope import require_library
from tests._fake_args import fake_session, present


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

START = datetime(2023, 10, 10, 12, 0, tzinfo=UTC)


def _fixes(offset_s: float, n: int, lat: float = 38.72, lon: float = -9.14) -> list[TrackFix]:
    return [
        TrackFix(
            t_utc=START + timedelta(seconds=offset_s + i),
            lat=lat + i * 1e-4,
            lon=lon,
            alt_m=20.0,
            speed_mps=1.5,
            t_media_s=float(i),
        )
        for i in range(n)
    ]


# --- offline: the routes --------------------------------------------------------------------------


def test_the_four_routes_are_mapped_and_need_a_library() -> None:
    api_routes = [r for r in router.routes if isinstance(r, APIRoute)]
    mapped = {
        (method, route.path.removeprefix('/library'))
        for route in api_routes
        if route.path.startswith('/library/')
        for method in route.methods or ()
    }
    assert {
        ('GET', '/tracks'),
        ('GET', '/tracks/{track_id}'),
        ('POST', '/tracks/gpx'),
        ('GET', '/videos'),
    } <= mapped
    ours = {
        '/library/tracks',
        '/library/tracks/{track_id}',
        '/library/tracks/gpx',
        '/library/videos',
    }
    for route in api_routes:
        if route.path in ours:
            assert require_library in {d.call for d in route.dependant.dependencies}, route.path


@pytest.mark.asyncio
async def test_a_track_id_that_is_no_uuid_is_a_404_not_a_500(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(HTTPException) as caught:
        await routes.get_track_route('nope', fake_session(), TrackQuery())
    assert caught.value.status_code == 404


@pytest.mark.asyncio
async def test_a_foreign_cursor_is_a_400(
    monkeypatch: pytest.MonkeyPatch, bound_library: Any
) -> None:
    async def refuse(*_args: Any) -> Any:
        raise CursorError('not ours')

    monkeypatch.setattr(routes.service, 'list_videos', refuse)
    monkeypatch.setattr(routes, 'current_project_id', uuid.uuid4)
    with pytest.raises(HTTPException) as caught:
        await routes.list_videos_route(fake_session(), PageQuery(cursor='x'))
    assert caught.value.status_code == 400


def test_a_date_bound_is_the_whole_day() -> None:
    assert service.parse_bound('2019-06-30', end=False) == datetime(2019, 6, 30, tzinfo=UTC)
    assert service.parse_bound('2019-06-30', end=True) == datetime(
        2019, 6, 30, 23, 59, 59, 999999, tzinfo=UTC
    )
    assert service.parse_bound('2019-06-30T10:00:00+02:00', end=False) == datetime(
        2019, 6, 30, 8, tzinfo=UTC
    )
    assert service.parse_bound(None, end=True) is None
    with pytest.raises(ValueError, match='Invalid isoformat'):
        service.parse_bound('last week', end=False)


def test_an_unknown_table_source_kind_fails_closed() -> None:
    assert service.WIRE_SOURCE_KIND == {
        'video_embedded': 'video',
        'gpx_file': 'gpx',
        'gpx_upload': 'gpx',
    }


def test_a_track_card_is_titled_by_its_source_never_by_its_file_name() -> None:
    row = {
        'track_id': uuid.uuid4(),
        'source_kind': 'gpx_upload',
        'device': None,
        'file_name': 'derived_hero8_track.gpx',
        'start_utc': START,
        'end_utc': START + timedelta(minutes=5),
        'n_points': 11,
        'min_lon': -9.2,
        'min_lat': 38.7,
        'max_lon': -9.1,
        'max_lat': 38.8,
        'image_id': None,
    }
    gpx = service.track_card(row)
    assert (gpx.title, gpx.file_name) == (
        'GPS track of October 10, 2023',
        'derived_hero8_track.gpx',
    )
    assert gpx.source_label == 'GPX file'
    video = service.track_card({**row, 'source_kind': 'video_embedded', 'image_id': uuid.uuid4()})
    assert video.title == 'Track from a video of October 10, 2023'
    assert video.source_label == 'Video'


# --- against PostgreSQL ---------------------------------------------------------------------------


@pytest.fixture
def world(pg: PgDatabase) -> dict[str, Any]:
    from _research_seed import make_project

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return {
            'project': make_project(conn, f'trk-{uuid.uuid4().hex[:8]}'),
            'other': make_project(conn, f'oth-{uuid.uuid4().hex[:8]}'),
            'pg': pg,
        }


async def _store(
    project: uuid.UUID, kind: str, name: str, fixes: list[TrackFix], video_key: int | None = None
) -> list[int]:
    from src.db.session import project_tx

    async with async_session_factory()() as session, project_tx(session, project):
        return await service.store_segments(
            session,
            project,
            source_kind=kind,
            video_key=video_key,
            file_name=name,
            device='GoPro',
            segments=[fixes],
            policy='store',
        )


def _video(pg: PgDatabase, project: uuid.UUID, name: str) -> tuple[int, uuid.UUID]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        photo_key, image_id = video_photo(conn, project, f'source/m/{name}', 9)
        row = conn.execute(
            'INSERT INTO library_videos (project_id, content_key, path, size_bytes, duration_s, codec, '
            "has_track, capture, photo_key) VALUES (%s, %s, %s, 9, 12.5, 'hvc1', true, "
            '\'{"taken_local": "2023-10-10T14:00:00"}\'::jsonb, %s) RETURNING video_key',
            (project, f'source/m/{name}', f'source/m/{name}', photo_key),
        ).fetchone()
    assert row is not None
    return row[0], image_id


async def _list(project: uuid.UUID, query: TracksQuery) -> Tracks:
    async with async_session_factory()() as session:
        return await service.list_tracks(session, project, query)


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_list_pages_by_cursor_maps_the_source_kind_and_names_the_video(
    world: dict[str, Any],
) -> None:
    project, pg = world['project'], world['pg']
    video_key, image_id = _video(pg, project, 'clip.mp4')
    await _store(project, 'video_embedded', 'clip.mp4', _fixes(0, 3), video_key)
    await _store(project, 'gpx_file', 'a.gpx', _fixes(86_400, 3))
    await _store(project, 'gpx_upload', 'b.gpx', _fixes(172_800, 3))

    first = await _list(project, TracksQuery(limit=2))
    second = await _list(project, TracksQuery(limit=2, cursor=first.next_cursor))

    Tracks.model_validate(first.model_dump())
    assert [t.file_name for t in first.tracks] == ['b.gpx', 'a.gpx'], 'newest first'
    assert [t.file_name for t in second.tracks] == ['clip.mp4']
    assert second.next_cursor is None
    assert (first.total, second.total) == (3, 3), 'the total is carried, not counted again'
    cards = {t.file_name: t for t in [*first.tracks, *second.tracks]}
    assert {n: c.source_kind for n, c in cards.items()} == {
        'b.gpx': 'gpx',
        'a.gpx': 'gpx',
        'clip.mp4': 'video',
    }
    assert cards['clip.mp4'].image_id == image_id.hex
    assert cards['a.gpx'].image_id is None
    assert cards['a.gpx'].bbox == pytest.approx([-9.14, 38.72, -9.14, 38.7202])


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_list_filters_by_range_and_never_serves_another_project(
    world: dict[str, Any],
) -> None:
    project, other = world['project'], world['other']
    await _store(project, 'gpx_file', 'old.gpx', _fixes(0, 3))
    await _store(project, 'gpx_file', 'new.gpx', _fixes(40 * 86_400, 3))
    await _store(other, 'gpx_file', 'foreign.gpx', _fixes(0, 3))

    only_new = await _list(project, TracksQuery(**{'from': '2023-11-01'}))
    all_mine = await _list(project, TracksQuery())

    assert [t.file_name for t in only_new.tracks] == ['new.gpx']
    until = await _list(project, TracksQuery(to='2023-10-11'))
    assert [t.file_name for t in until.tracks] == ['old.gpx']
    assert sorted(t.file_name for t in all_mine.tracks) == ['new.gpx', 'old.gpx']
    with pytest.raises(CursorError):
        await _list(project, TracksQuery(cursor='not-a-cursor'))


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_track_serves_its_line_a_page_of_points_and_the_photos_along_it(
    world: dict[str, Any],
) -> None:
    project, other, pg = world['project'], world['other'], world['pg']
    (track_key,) = await _store(project, 'gpx_file', 'day.gpx', _fixes(0, 5))
    await _store(other, 'gpx_file', 'foreign.gpx', _fixes(0, 5))
    _photo_at(pg, project, 'inside', 38.7201, -9.14, START + timedelta(seconds=2))
    _photo_at(pg, project, 'wrong-time', 38.7201, -9.14, START + timedelta(days=3))
    _photo_at(pg, project, 'wrong-place', 10.0, 10.0, START + timedelta(seconds=2))
    async with async_session_factory()() as session:
        card = (await service.list_tracks(session, project, TracksQuery())).tracks[0]

    async def detail(track_id: str, query: TrackQuery) -> Track | None:
        async with async_session_factory()() as session:
            return await service.track_detail(session, project, uuid.UUID(track_id), query)

    page = await detail(card.track_id, TrackQuery(limit=3))
    rest = await detail(
        card.track_id, TrackQuery(limit=3, points_cursor=present(page).next_points_cursor)
    )

    assert page is not None
    assert rest is not None
    Track.model_validate(page.model_dump())
    assert page.line.coordinates[0] == [-9.14, 38.72]
    assert len(page.points) == 3
    assert len(rest.points) == 2
    assert rest.next_points_cursor is None
    assert page.points[0].t_utc == '2023-10-10T12:00:00Z'
    assert (page.points[0].alt_m, page.points[0].speed_mps) == (20.0, 1.5)
    assert len(page.photos_along) == 1
    assert page.photos_along[0].taken_utc == '2023-10-10T12:00:02Z'
    assert track_key
    foreign = await _list(world['other'], TracksQuery())
    assert await detail(foreign.tracks[0].track_id, TrackQuery()) is None, (
        'another project: not found'
    )


def _photo_at(
    pg: PgDatabase, project: uuid.UUID, name: str, lat: float, lon: float, taken: datetime
) -> None:
    from _storage_seed import photo

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        key = photo(conn, project, name)
        conn.execute(
            'INSERT INTO photo_state (photo_key, project_id, taken_local, taken_utc, time_source, lat, '
            'lon, location_source, favourite, hidden, archived, revision, updated_at) '
            "VALUES (%s, %s, %s, %s, 'exif', %s, %s, 'exif', false, false, false, 1, now())",
            (key, project, taken.replace(tzinfo=None), taken.replace(tzinfo=None), lat, lon),
        )


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_video_list_pages_and_serves_the_file_name_and_taken_time(
    world: dict[str, Any],
) -> None:
    project, other, pg = world['project'], world['other'], world['pg']
    for name in ('a.mp4', 'b.mp4', 'c.mp4'):
        _video(pg, project, name)
    _video(pg, other, 'foreign.mp4')

    async def page(cursor: str | None) -> Videos:
        async with async_session_factory()() as session:
            return await service.list_videos(session, project, PageQuery(limit=2, cursor=cursor))

    first = await page(None)
    second = await page(first.next_cursor)

    Videos.model_validate(first.model_dump())
    assert [v.file_name for v in first.videos] == ['c.mp4', 'b.mp4']
    assert [v.file_name for v in second.videos] == ['a.mp4']
    assert second.next_cursor is None
    assert first.total == 3
    assert first.videos[0].taken_local == '2023-10-10T14:00:00'
    assert (first.videos[0].duration_s, first.videos[0].codec, first.videos[0].has_track) == (
        12.5,
        'hvc1',
        True,
    )


GPX = (
    b'<?xml version="1.0"?><gpx version="1.1" creator="Edge" xmlns="http://www.topografix.com/GPX/1/1">'
    b'<trk><trkseg><trkpt lat="38.7" lon="-9.1"><time>2019-06-14T08:00:00Z</time></trkpt>'
    b'<trkpt lat="38.8" lon="-9.2"><time>2019-06-14T08:00:05Z</time></trkpt></trkseg></trk></gpx>'
)


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_an_uploaded_gpx_is_stored_as_tracks_and_a_refused_one_stores_nothing(
    world: dict[str, Any],
) -> None:
    project = world['project']
    async with async_session_factory()() as session:
        stored = await service.upload_gpx(session, project, [('day.gpx', GPX)])
    assert stored.total == 1
    assert (stored.tracks[0].file_name, stored.tracks[0].source_kind, stored.tracks[0].device) == (
        'day.gpx',
        'gpx',
        'Edge',
    )
    bomb = b'<?xml version="1.0"?><!DOCTYPE gpx [<!ENTITY a "x">]><gpx version="1.1">&a;</gpx>'
    async with async_session_factory()() as session:
        mixed = await service.upload_gpx(
            session,
            project,
            [('bomb.gpx', bomb), ('ok.gpx', GPX), ('junk.gpx', b'<html/>')],
        )
    assert [(f.file_name, f.accepted, f.code) for f in mixed.files] == [
        ('bomb.gpx', False, 'dtd_forbidden'),
        ('ok.gpx', True, None),
        ('junk.gpx', False, 'not_gpx'),
    ], 'one answer per file, in the order sent; the good file is kept beside the bad ones'
    assert all(f.sentence for f in mixed.files if not f.accepted)
    assert [t.track_id for t in mixed.tracks] == mixed.files[1].track_ids
    after = await _list(project, TracksQuery())
    assert sorted(t.file_name for t in after.tracks) == ['day.gpx', 'ok.gpx']

    with psycopg.connect(world['pg'].conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO project_settings (project_id, location_policy, updated_by) '
            "VALUES (%s, 'drop', 'test') ON CONFLICT (project_id) DO UPDATE SET location_policy = 'drop'",
            (project,),
        )
    async with async_session_factory()() as session:
        dropped = await service.upload_gpx(session, project, [('c.gpx', GPX)])
    assert dropped.total == 0
