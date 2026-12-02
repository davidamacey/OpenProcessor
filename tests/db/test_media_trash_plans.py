"""Plans of the statements the trash of videos and GPS tracks runs (lane L-V4; pending the wave run: needs
PostgreSQL 18 and the library of ``_library_media_trash_seed``: 100,000 videos and 10,000 tracks of 100
points, 2 percent in the trash, beside a neighbour of the same size).

Each statement is captured from the repository function that runs it (so this test reads the SQL the
product sends, not a copy), then explained as the owner role with the planner at its defaults: the plan
must name the index of the statement and hold no sequential scan of a large table.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import _library_media_trash_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from sqlalchemy import event
from sqlalchemy.engine import Engine

from src.db.repos import (
    library_media_trash as repo,
    library_metadata,
    library_track_reads,
    library_video_reads,
)
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {'library_videos', 'media_tracks', 'media_track_points'}
VIDEO_INDEX, TRACK_INDEX = 'ix_library_videos_trashed', 'ix_media_tracks_trashed'


@pytest.fixture(scope='module')
def world(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project, _neighbour = seed.seed_plan_library(conn)
        video = conn.execute(
            'SELECT video_key, video_id FROM library_videos WHERE project_id = %s '
            'AND trashed_at IS NOT NULL ORDER BY video_key LIMIT 1',
            (project,),
        ).fetchone()
        track = conn.execute(
            'SELECT track_key, track_id, start_utc FROM media_tracks WHERE project_id = %s '
            'AND video_key IS NULL ORDER BY track_key LIMIT 1',
            (project,),
        ).fetchone()
        assert video
        assert track
        yield conn, project, video, track


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


def _problems(conn: Any, name: str, indexes: set[str], statement: str, params: Any) -> list[str]:
    plan = app_explain(conn, 'EXPLAIN (FORMAT JSON) ' + statement, params).fetchone()[0]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    nodes = list(_nodes(plan[0]['Plan']))
    used = {n.get('Index Name') for n in nodes}
    problems = [f'{name}: the plan does not use {sorted(indexes - used)}'] if indexes - used else []
    problems += [
        f'{name}: sequential scan of {n["Relation Name"]}'
        for n in nodes
        if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') in LARGE
    ]
    return problems


async def test_every_statement_names_its_index_and_scans_no_large_table(world) -> None:
    conn, project, video, track = world
    watermark = dt.datetime.now(dt.UTC)
    after = (watermark, 1 << 40)
    captured: list[tuple[str, str, Any]] = []
    label = {'name': ''}

    def capture(
        _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, _many: Any
    ) -> None:
        if (
            statement.lstrip().upper().startswith(('SELECT', 'UPDATE'))
            and 'set_config' not in statement
        ):
            captured.append((label['name'], statement, parameters))

    steps: list[tuple[str, set[str], Any]] = []
    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        async with async_session_factory()() as session, project_tx(session, project):
            reads = [
                ('video list', {VIDEO_INDEX}, repo.trash_page(session, project, repo.VIDEO, after=None, limit=101)),
                ('video list, next page', {VIDEO_INDEX}, repo.trash_page(session, project, repo.VIDEO, after=after, limit=101)),
                ('track list', {TRACK_INDEX}, repo.trash_page(session, project, repo.TRACK, after=None, limit=101)),
                ('track list, next page', {TRACK_INDEX}, repo.trash_page(session, project, repo.TRACK, after=after, limit=101)),
                ('video count', {VIDEO_INDEX}, repo.trash_total(session, project, repo.VIDEO)),
                ('track count', {TRACK_INDEX}, repo.trash_total(session, project, repo.TRACK)),
                ('empty counts', {VIDEO_INDEX, TRACK_INDEX}, repo.media_counts(session, project, watermark)),
                ('expiry probe', {VIDEO_INDEX, TRACK_INDEX}, repo.has_expired_media(session, project, watermark)),
                ('video chunk page', {VIDEO_INDEX}, repo.chunk_page(session, project, repo.VIDEO, watermark, 1000)),
                ('track chunk page', {TRACK_INDEX}, repo.chunk_page(session, project, repo.TRACK, watermark, 1000)),
                ('lock videos', set(), repo.lock_videos_for_erase(session, project, [video[0]], watermark)),
                ('lock tracks', {'pk_media_tracks'}, repo.lock_tracks_for_erase(session, project, [track[0]], watermark)),
                ('trash videos', {'uq_library_videos_video_id'}, repo.set_trashed(session, project, repo.VIDEO, [video[1]], trash=True)),
                ('restore tracks', {'uq_media_tracks_track_id'}, repo.set_trashed(session, project, repo.TRACK, [track[1]], trash=False)),
                ('embedded probe', {'uq_media_tracks_track_id'}, repo.embedded_track_ids(session, project, [track[1]])),
                ('embedded points', {'ix_media_tracks_video'}, repo.embedded_points(session, [video[0]])),
                ('video by image id', {'uq_library_videos_video_id'}, library_video_reads.video_by_image_id(session, project, video[1])),
                ('track by id', {'uq_media_tracks_track_id'}, library_track_reads.track_by_id(session, project, track[1])),
                ('track span', {'uq_media_tracks_track_id'}, library_metadata.track_span(session, project, track[1])),
                ('covering track', {'ix_media_tracks_start'}, library_metadata.covering_track_id(session, project, track[2].replace(tzinfo=None))),
                ('covering tracks', {'ix_media_tracks_start'}, library_video_reads.covering_tracks(session, project, start=track[2], end=track[2])),
            ]  # fmt: skip
            expected: dict[str, set[str]] = {}
            for name, indexes, call in reads:
                label['name'] = name
                expected[name] = indexes
                await call
            steps = [(n, i, None) for n, i, _ in reads]
    finally:
        event.remove(Engine, 'before_cursor_execute', capture)

    seen = {name for name, _, _ in captured}
    problems = [f'{name}: no statement was captured' for name, _, _ in steps if name not in seen]
    for name, statement, parameters in captured:
        if name in expected:
            problems += _problems(conn, name, expected[name], statement, parameters)
    assert problems == []
