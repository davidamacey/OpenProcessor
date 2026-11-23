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
from sqlalchemy import event
from sqlalchemy.engine import Engine

from src.db.repos import library_files, library_track_reads, library_tracks, library_videos
from src.db.session import async_session_factory, project_tx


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


def _check(conn: Any, name: str, index: str, statement: str, params: Any) -> list[str]:
    plan = conn.execute('EXPLAIN (FORMAT JSON) ' + statement, params).fetchone()[0]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    nodes = list(_nodes(plan[0]['Plan']))
    problems = []
    if index not in {n.get('Index Name') for n in nodes}:
        problems.append(f'{name}: the plan does not use {index}')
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
        if (
            statement.lstrip().upper().startswith(('SELECT', 'DELETE'))
            and 'set_config' not in statement
        ):
            captured.append((label['name'], statement, parameters))

    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        async with async_session_factory()() as session, project_tx(session, project):
            reads = library_track_reads
            steps = [
                (
                    'tracks first page',
                    'ix_media_tracks_start',
                    reads.tracks_page(
                        session, project, time_from=None, time_to=None, after=None, limit=101
                    ),
                ),
                (
                    'tracks next page',
                    'ix_media_tracks_start',
                    reads.tracks_page(
                        session,
                        project,
                        time_from=None,
                        time_to=None,
                        after=[end.isoformat(), track_key],
                        limit=101,
                    ),
                ),
                (
                    'track by id',
                    'uq_media_tracks_track_id',
                    reads.track_by_id(session, project, track_id),
                ),
                (
                    'points page',
                    'pk_media_track_points',
                    reads.points_page(session, track_key, after_seq=-1, limit=501),
                ),
                (
                    'photos along',
                    'ix_photo_state_location',
                    reads.photos_along(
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
                    reads.videos_page(session, project, after=None, limit=101),
                ),
                (
                    'videos next page',
                    'ix_library_videos_recent',
                    reads.videos_page(session, project, after=[10**9], limit=101),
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
                    library_files.photos_by_storage_key(session, project, [storage_key]),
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
        if name in expected:
            problems += _check(conn, name, expected[name], statement, parameters)
    assert problems == []
