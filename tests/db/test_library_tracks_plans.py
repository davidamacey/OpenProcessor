"""Plans of the statements the track, video and bundle code of the library runs (pending the wave run:
needs PostgreSQL 18 and a library of about 100,000 photos with its tracks).

Each statement is captured from the repository function that runs it (so this test reads the SQL the
product sends, not a copy), then explained as the owner role with the planner at its defaults: the plan
must name the index of the statement and hold no sequential scan of a large table. The tables are those of
``_library_seed.seed_library``: a library beside a neighbour that holds more rows of every table.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import _library_seed as seed
import psycopg
import pytest
from _app_plan import app_explain, app_plan_with_bodies, binds_settings
from _site_plan import capturing, check_captured, undone_session
from sqlalchemy import event
from sqlalchemy.engine import Engine

from src.db.repos import (
    library_files,
    library_track_reads,
    library_tracks,
    library_trash,
    library_videos,
)
from src.db.session import async_session_factory, project_tx
from src.domain.geo_box import GeoBox


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {
    'photos',
    'photo_state',
    'photo_capture',
    'media_tracks',
    'media_track_points',
    'library_videos',
}


@pytest.fixture(scope='module')
def library(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library(conn)
        track = conn.execute(
            'SELECT track_key, track_id, video_key, min_lon, min_lat, max_lon, max_lat, start_utc, end_utc '
            'FROM media_tracks WHERE project_id = %s ORDER BY track_key LIMIT 1',
            (project,),
        ).fetchone()
        storage_key = conn.execute(
            'SELECT storage_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 1',
            (project,),
        ).fetchone()
        video = conn.execute(
            'SELECT content_key FROM library_videos WHERE project_id = %s ORDER BY video_key LIMIT 1',
            (project,),
        ).fetchone()
        assert storage_key is not None
        assert video is not None
        yield conn, project, track, storage_key[0], video[0]


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


def _check_with_bodies(
    conn: Any, name: str, index: str, statement: str, params: Any, project: Any
) -> list[str]:
    """``_check`` of a statement that calls a definer function: its body reads the index for the bound
    project (``schema_0024/definer_reads.py``), so the body's plan is read with the statement's."""
    plan = app_plan_with_bodies(conn, statement, params, project=project)
    problems = [] if index in plan else [f'{name}: the plan does not use {index}']
    problems += [f'{name}: sequential scan of {t}' for t in LARGE if f'Seq Scan on {t} ' in plan]
    return problems


def _check(conn: Any, name: str, index: str, statement: str, params: Any) -> list[str]:
    plan = app_explain(conn, 'EXPLAIN (FORMAT JSON) ' + statement, params).fetchone()[0]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    nodes = list(_nodes(plan[0]['Plan']))
    problems = []
    if index not in {n.get('Index Name') for n in nodes}:
        problems.append(
            f'{name}: the plan does not use {index} (uses {sorted(i for i in {n.get("Index Name") for n in nodes} if i)})'
        )
    problems += [
        f'{name}: sequential scan of {n["Relation Name"]}'
        for n in nodes
        if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') in LARGE
    ]
    return problems


async def test_every_statement_names_its_index_and_scans_no_large_table(library) -> None:
    conn, project, track, storage_key, content_key = library
    track_key, track_id, video_key, west, south, east, north, start, end = track
    captured: list[tuple[str, str, Any]] = []
    label = {'name': ''}

    def capture(
        _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, _many: Any
    ) -> None:
        if statement.lstrip().upper().startswith(('SELECT', 'DELETE')) and not binds_settings(
            statement
        ):
            captured.append((label['name'], statement, parameters))

    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        async with async_session_factory()() as session, project_tx(session, project):
            steps = [
                (
                    'tracks first page',
                    'ix_media_tracks_start',
                    library_track_reads.tracks_page(
                        session, project, time_from=None, time_to=None, after=None, limit=101
                    ),
                ),
                (
                    'tracks next page',
                    'ix_media_tracks_start',
                    library_track_reads.tracks_page(
                        session,
                        project,
                        time_from=None,
                        time_to=None,
                        after=[end.isoformat(), track_key],
                        limit=101,
                    ),
                ),
                (
                    'map routes in a viewport',
                    'ix_media_tracks_start',
                    library_track_reads.map_routes(
                        session,
                        project,
                        time_from=None,
                        time_to=None,
                        box=GeoBox(west=west - 1, south=south - 1, east=east + 1, north=north + 1),
                        limit=501,
                    ),
                ),
                (
                    'track by id',
                    'uq_media_tracks_track_id',
                    library_track_reads.track_by_id(session, project, track_id),
                ),
                (
                    'points page',
                    'pk_media_track_points',
                    library_track_reads.points_page(session, track_key, after_seq=-1, limit=501),
                ),
                (
                    'photos along',
                    'ix_photo_state_location',
                    library_track_reads.photos_along(
                        session,
                        project,
                        box=(west, south, east, north),
                        start_utc=start,
                        end_utc=end,
                    ),
                ),
                (
                    'videos page',
                    'ix_library_videos_recent',
                    library_track_reads.videos_page(session, project, after=None, limit=101),
                ),
                (
                    'videos next page',
                    'ix_library_videos_recent',
                    library_track_reads.videos_page(session, project, after=[10**9], limit=101),
                ),
                (
                    'known videos',
                    'uq_library_videos_content_key',
                    library_videos.known_videos(session, project, [content_key]),
                ),
                (
                    'videos by content key',
                    'uq_library_videos_content_key',
                    library_files.videos_by_content_key(session, project, [content_key]),
                ),
                (
                    'photo by storage key',
                    'ix_photos_storage_key',
                    library_files.stored_at_keys(session, project, [storage_key]),
                ),
                (
                    'embedded tracks of a video',
                    'ix_media_tracks_video',
                    library_videos.delete_embedded_tracks(session, [video_key or 0]),
                ),
                (
                    'tracks to coarsen',
                    'ix_media_tracks_start',
                    library_tracks.tracks_to_coarsen(
                        session, project, (dt.datetime(2099, 1, 1, tzinfo=dt.UTC), 10**9), 20
                    ),
                ),
                (
                    'cards of stored tracks',
                    'pk_media_tracks',
                    library_track_reads.cards_by_keys(session, project, [track_key]),
                ),
            ]
            expected = {}
            for name, index, call in steps:
                label['name'] = name
                expected[name] = index
                await call
    finally:
        event.remove(Engine, 'before_cursor_execute', capture)

    problems: list[str] = []
    seen = {name for name, _, _ in captured}
    problems += [f'{name}: no statement was captured' for name in expected if name not in seen]
    for name, statement, parameters in captured:
        if name in expected and 'public.op_' in statement:
            problems += _check_with_bodies(
                conn, name, expected[name], statement, parameters, project
            )
        elif name in expected:
            problems += _check(conn, name, expected[name], statement, parameters)
    assert problems == []


NEIGHBOUR_TRACKS = 200_000


async def test_the_library_map_reads_its_tracks_by_the_project_index_beside_a_big_neighbour(
    library,
) -> None:
    """The map's count and box read every visible track of one library. Among the 500 tracks of the
    seed a scan of the whole table is the cheapest plan, so a neighbour project is given 200,000
    more (as a core database holds); then the project's own rows must be reached by an index."""
    conn, project, *_ = library
    neighbour = conn.execute(
        'SELECT DISTINCT project_id FROM media_tracks WHERE project_id <> %s LIMIT 1', (project,)
    ).fetchone()
    assert neighbour is not None
    conn.execute(
        'INSERT INTO media_tracks (project_id, source_kind, file_name, start_utc, end_utc, '
        'n_points, min_lat, min_lon, max_lat, max_lon, simplified, policy_applied) '
        "SELECT %s, 'gpx_file', 'bulk-' || g || '.gpx', TIMESTAMPTZ '2018-01-01' + g * interval '1 hour', "
        "TIMESTAMPTZ '2018-01-01' + g * interval '1 hour' + interval '1 hour', 10, 40, 10, 41, 11, "
        "'[]', 'store' FROM generate_series(1, %s) AS g",
        (neighbour[0], NEIGHBOUR_TRACKS),
    )
    conn.execute('ANALYZE media_tracks')
    statement = library_track_reads.LOCATED_TRACKS.replace(':project', '%(project)s')
    problems = _check(
        conn, 'tracks of the library map', 'ix_media_tracks_start', statement, {'project': project}
    )
    plan = app_explain(conn, 'EXPLAIN (FORMAT JSON) ' + statement, {'project': project}).fetchone()[
        0
    ]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    used = {n.get('Index Name') for n in _nodes(plan[0]['Plan'])}
    # the unique (project_id, track_id) index also leads with the project: either reaches its rows
    if used & {'uq_media_tracks_track_id'}:
        problems = [p for p in problems if 'does not use' not in p]
    assert problems == [], f'indexes used: {used}'


def _new_track(video_key: int | None = None) -> library_tracks.NewTrack:
    start = dt.datetime(2031, 1, 1, tzinfo=dt.UTC)
    return library_tracks.NewTrack(
        source_kind='gpx_file',
        video_key=video_key,
        file_name='plan.gpx',
        device=None,
        start_utc=start,
        end_utc=start + dt.timedelta(minutes=2),
        n_points=2,
        bbox=(10.0, 40.0, 10.1, 40.1),
        simplified={},
        policy_applied='store',
    )


def _new_video(content_key: str) -> library_videos.NewVideo:
    return library_videos.NewVideo(
        content_key=content_key, path='plan.mp4', size_bytes=1, duration_s=1.0, codec=None,
        width=None, height=None, capture=None, has_track=False, start_utc=None, end_utc=None,
        container=None, codec_string=None, audio_codec=None, bit_depth=None, transfer=None,
        frame_rate=None, rotation_deg=None, start_offset_s=None, tracks_reader='none',
    )  # fmt: skip


def _points() -> list[library_tracks.NewPoint]:
    start = dt.datetime(2031, 1, 1, tzinfo=dt.UTC)
    return [
        library_tracks.NewPoint(start, 40.0, 10.0, None, None, None, None),
        library_tracks.NewPoint(
            start + dt.timedelta(minutes=2), 40.1, 10.1, None, None, None, None
        ),
    ]


async def test_the_track_writers_and_the_video_writers_read_their_keys(library) -> None:
    """The writers of tracks and videos run in a rolled-back transaction; each statement is explained as
    the application role."""
    conn, project, track, _storage_key, content_key = library
    track_key = track[0]
    start = dt.datetime(2031, 1, 1, tzinfo=dt.UTC)
    with capturing() as recorder:
        async with undone_session(project) as session:
            recorder.step('insert tracks', None)
            keys = await library_tracks.insert_tracks(session, project, [(_new_track(), _points())])
            recorder.step('delete file segments', 'ix_media_tracks_start')
            await library_tracks.delete_file_segments(
                session, project, source_kind='gpx_file', file_name='plan.gpx', start_utcs=[start]
            )
            recorder.step('points of a track', 'pk_media_track_points')
            await library_tracks.points_of(session, track_key)
            recorder.step('replace points', 'ix_media_track_points_time')
            await library_tracks.replace_points(
                session, project, track_key, _new_track(), _points()
            )
            recorder.step('delete tracks', 'pk_media_tracks')
            await library_tracks.delete_tracks(session, keys)
            recorder.step(
                'delete all tracks', ('ix_media_tracks_start', 'uq_media_tracks_track_id')
            )
            await library_tracks.delete_all_tracks(session, project)
            recorder.step('set storyboard', ('pk_library_videos', 'ix_library_videos_recent'))
            video_key = conn.execute(
                'SELECT video_key FROM library_videos WHERE project_id = %s LIMIT 1', (project,)
            ).fetchone()[0]
            await library_videos.set_storyboard(session, project, video_key, None)
            recorder.step('upsert videos', None)
            existing = conn.execute(
                'SELECT photo_key FROM library_videos WHERE video_key = %s', (video_key,)
            ).fetchone()[0]
            await library_videos.upsert_videos(
                session, project, [(existing, _new_video(content_key))]
            )
    check_captured(conn, recorder, project=project, large=LARGE)


async def test_the_trash_read_and_the_whole_project_counts_stay_off_the_photo_tables_by_scan(
    library,
) -> None:
    """The counts of every visible track and video read all of a project's rows, capped: the seed holds
    500 tracks and 2,000 videos, so a scan of those two is the cheapest plan (the track table at scale
    is read by ``test_the_library_map_reads_its_tracks_by_the_project_index_beside_a_big_neighbour``);
    what must stay off a scan are the photo tables the counts join."""
    conn, project, *_ = library
    with capturing() as recorder:
        async with undone_session(project) as session:
            recorder.step('trashed photos', ('pk_photo_state', 'ix_photo_state_added'))
            photo_keys = [
                r[0]
                for r in conn.execute(
                    'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 3',
                    (project,),
                )
            ]
            await library_trash.trashed_at_of(session, project, photo_keys)
            recorder.step('track total', None)
            await library_track_reads.track_total(session, project, None, None)
            recorder.step('located tracks', None)
            await library_track_reads.located_tracks(session, project)
            recorder.step('video total', None)
            await library_track_reads.video_total(session, project)
    check_captured(conn, recorder, project=project, large={'photos', 'photo_state'})
