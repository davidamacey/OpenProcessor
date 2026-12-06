"""Plans of the statements the video routes of a library run (pending the wave run: needs PostgreSQL 18 and the
library of ``_library_seed``: 2,000 videos, 500 tracks of which 100 embedded, 200,000 points, a neighbour).

Each statement is captured from the repository function that runs it (so this test reads the SQL the product
sends, not a copy), then explained as the owner role with the planner at its defaults: the plan must name the
index of the statement and hold no sequential scan of a large table. The covering read is also run with
``EXPLAIN (ANALYZE, BUFFERS)``, with and without a covering track, and the rows it examined are asserted to stay
within a week of tracks (the lookback of ``GPX_TRACK_LOOKBACK_S``) and printed for the gate.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import _library_video_seed as seed
import psycopg
import pytest
from _app_plan import app_explain, binds_settings
from sqlalchemy import event
from sqlalchemy.engine import Engine

from src.db.repos import library_video_reads as reads
from src.db.session import async_session_factory, project_tx
from src.domain.video_track_time import gpx_point_range


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {'media_tracks', 'media_track_points', 'library_videos'}
# a week of 6-hour tracks is 28 tracks; the covering read may examine a few more at its edges
COVERING_EXAMINED_MAX = 60


@pytest.fixture(scope='module')
def world(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, seed.seed_video_library(conn)


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


def _plan(conn: Any, statement: str, params: Any, options: str = 'FORMAT JSON') -> dict[str, Any]:
    plan = app_explain(conn, f'EXPLAIN ({options}) ' + statement, params).fetchone()[0]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    return plan[0]


def _problems(conn: Any, name: str, indexes: set[str], statement: str, params: Any) -> list[str]:
    nodes = list(_nodes(_plan(conn, statement, params)['Plan']))
    problems = []
    if not indexes & {n.get('Index Name') for n in nodes}:
        problems.append(f'{name}: the plan uses none of {sorted(indexes)}')
    problems += [
        f'{name}: sequential scan of {n["Relation Name"]}'
        for n in nodes
        if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') in LARGE
    ]
    return problems


def _examined(conn: Any, statement: str, params: Any) -> int:
    """Rows the statement's scans of ``media_tracks`` looked at: kept plus removed by a filter."""
    root = _plan(conn, statement, params, 'ANALYZE, BUFFERS, FORMAT JSON')['Plan']
    return sum(
        n['Actual Rows'] * n['Actual Loops'] + n.get('Rows Removed by Filter', 0)
        for n in _nodes(root)
        if n.get('Relation Name') == 'media_tracks'
    )


async def test_every_statement_names_its_index_and_scans_no_large_table(world) -> None:
    conn, w = world
    captured: list[tuple[str, str, Any]] = []
    label = {'name': ''}

    def capture(
        _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, _many: Any
    ) -> None:
        if statement.lstrip().upper().startswith('SELECT') and not binds_settings(statement):
            captured.append((label['name'], statement, parameters))

    covered_low, covered_high = gpx_point_range(w.covered_start, w.covered_end)
    photo_key = conn.execute(
        'SELECT photo_key FROM library_videos WHERE video_key = %s', (w.embedded_video_key,)
    ).fetchone()[0]
    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        async with async_session_factory()() as session, project_tx(session, w.project):
            steps = [
                (
                    'video by image id',
                    {'uq_photos_image_id'},
                    reads.video_by_image_id(session, w.project, w.embedded_video_id),
                ),
                (
                    'stream facts of the clips of a render',
                    {'uq_library_videos_photo'},
                    reads.facts_by_photo_keys(session, w.project, [photo_key]),
                ),
                (
                    'storyboards of the videos of a page of moments',
                    {'uq_library_videos_photo'},
                    reads.storyboards_by_photo_keys(session, w.project, [photo_key]),
                ),
                (
                    'embedded tracks',
                    {'ix_media_tracks_video'},
                    reads.embedded_tracks(session, w.project, w.embedded_video_key),
                ),
                (
                    'covering tracks',
                    {'ix_media_tracks_start'},
                    reads.covering_tracks(
                        session, w.project, start=w.covered_start, end=w.covered_end
                    ),
                ),
                (
                    'covering tracks, none covers',
                    {'ix_media_tracks_start'},
                    reads.covering_tracks(
                        session, w.project, start=w.lonely_start, end=w.lonely_end
                    ),
                ),
                (
                    'points of an embedded track',
                    {'ix_media_track_points_time', 'pk_media_track_points'},
                    reads.track_points(
                        session,
                        track_keys=w.embedded_track_keys,
                        last_seqs=[399] * len(w.embedded_track_keys),
                        stride=2,
                        time_from=dt.datetime(2000, 1, 1, tzinfo=dt.UTC),
                        time_to=dt.datetime(2100, 1, 1, tzinfo=dt.UTC),
                    ),
                ),
                (
                    'points of a covering track',
                    {'ix_media_track_points_time', 'pk_media_track_points'},
                    reads.track_points(
                        session,
                        track_keys=[w.covered_track_key],
                        last_seqs=[399],
                        stride=1,
                        time_from=covered_low,
                        time_to=covered_high,
                    ),
                ),
                (
                    'videos along a track',
                    {'ix_library_videos_time'},
                    reads.videos_along(
                        session,
                        w.project,
                        track_start=w.along_start,
                        track_end=w.along_end,
                        after=None,
                        limit=101,
                    ),
                ),
                (
                    'videos along a track, next page',
                    {'ix_library_videos_time'},
                    reads.videos_along(
                        session,
                        w.project,
                        track_start=w.along_start,
                        track_end=w.along_end,
                        after=[w.along_start.isoformat(), 0],
                        limit=101,
                    ),
                ),
                (
                    'videos along a track, count',
                    {'ix_library_videos_time'},
                    reads.videos_along_total(
                        session, w.project, track_start=w.along_start, track_end=w.along_end
                    ),
                ),
            ]
            expected: dict[str, set[str]] = {}
            for name, indexes, call in steps:
                label['name'] = name
                expected[name] = indexes
                await call
    finally:
        event.remove(Engine, 'before_cursor_execute', capture)

    seen = {name for name, _, _ in captured}
    problems = [f'{name}: no statement was captured' for name in expected if name not in seen]
    for name, statement, parameters in captured:
        if name in expected:
            problems += _problems(conn, name, expected[name], statement, parameters)
    assert problems == []

    for name in ('covering tracks', 'covering tracks, none covers'):
        statement, parameters = next((s, p) for n, s, p in captured if n == name)
        examined = _examined(conn, statement, parameters)
        print(f'rows of media_tracks examined by "{name}": {examined}')
        assert examined <= COVERING_EXAMINED_MAX, (name, examined)
