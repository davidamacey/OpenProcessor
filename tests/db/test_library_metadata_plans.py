"""Plans of the statements the metadata edits, keywords, geotag and report run (pending the wave run:
needs PostgreSQL 18 and a library of about 100,000 photos with its tracks).

Each statement is captured from the code that runs it (so this test reads the SQL the product sends,
not a copy), then explained as the owner role with the planner at its defaults: the plan must name the
index of the statement and hold no sequential scan of a large table. The tables are those of
``_library_seed.seed_library``: a library beside a neighbour that holds more rows of every table
(camera serials on a fifth of the photos, keyword entities and memberships, tracks with points); this
test adds finished jobs of the report kind. The report job's grouped statements read every capture row
by design and are bounded by a statement timeout instead.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import _library_seed as seed
import psycopg
import pytest
from _app_plan import app_explain, binds_settings
from sqlalchemy import event, text
from sqlalchemy.engine import Engine

from src.db.repos import library_keywords, library_metadata, library_report
from src.db.session import async_session_factory, project_tx
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {'photos', 'photo_state', 'photo_capture', 'media_tracks', 'media_track_points'}


@pytest.fixture(scope='module')
def library(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library(conn)
        conn.execute(
            'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, finished_at) '
            "SELECT %s, CASE WHEN n %% 3 = 0 THEN 'library_metadata_report' ELSE 'library_scan' END, "
            "'library', 'completed', interval '1 hour', 'plan-test', now() FROM generate_series(1, 3000) n",
            (project,),
        )
        conn.execute('ANALYZE jobs')
        track = conn.execute(
            'SELECT track_key, track_id, start_utc FROM media_tracks WHERE project_id = %s '
            'ORDER BY track_key LIMIT 1',
            (project,),
        ).fetchone()
        entity = conn.execute(
            "SELECT entity_key FROM entity_state WHERE project_id = %s AND kind = 'keyword' LIMIT 1",
            (project,),
        ).fetchone()
        assert track is not None
        assert entity is not None
        yield conn, project, track, entity[0]


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


def _check(conn: Any, name: str, index: str | None, statement: str, params: Any) -> list[str]:
    plan = app_explain(conn, 'EXPLAIN (FORMAT JSON) ' + statement, params).fetchone()[0]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    nodes = list(_nodes(plan[0]['Plan']))
    problems = []
    if index is not None and index not in {n.get('Index Name') for n in nodes}:
        problems.append(f'{name}: the plan does not use {index}')
    problems += [
        f'{name}: sequential scan of {n["Relation Name"]}'
        for n in nodes
        if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') in LARGE
    ]
    return problems


async def test_every_statement_names_its_index_and_scans_no_large_table(library) -> None:
    conn, project, track, keyword = library
    track_key, track_id, start = track
    captured: list[tuple[str, str, Any]] = []
    label = {'name': ''}

    def capture(
        _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, _many: Any
    ) -> None:
        if statement.lstrip().upper().startswith('SELECT') and not binds_settings(statement):
            captured.append((label['name'], statement, parameters))

    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        async with async_session_factory()() as session, project_tx(session, project):
            scope = await query.library_scope(session, project)
            spec = query.ListSpec
            steps: list[tuple[str, str | None, Any]] = [
                (
                    'serial suffix',
                    'ix_photo_capture_serial',
                    query.count_spec(
                        session, scope, None, spec(LibraryFilterSpec(serial_suffix='SN10')), cap=201
                    ),
                ),
                (
                    'folder prefix',
                    'ix_photos_storage_key_c',
                    query.count_spec(
                        session, scope, None, spec(LibraryFilterSpec(folder='p/1')), cap=201
                    ),
                ),
                (
                    'track by id',
                    'uq_media_tracks_track_id',
                    library_metadata.track_span(session, project, track_id),
                ),
                (
                    'photos in the span',
                    'ix_photo_state_taken',
                    library_metadata.unlocated_in_span(
                        session,
                        project,
                        start,
                        start + dt.timedelta(hours=1),
                        0,
                    ),
                ),
                (
                    'fixes around',
                    'ix_media_track_points_time',
                    library_metadata.fixes_around(session, track_key, 0, list(range(1, 1001))),
                ),
                (
                    'keyword tree',
                    'uq_entity_state_keyword',
                    library_keywords.keyword_page(session, project, None, 101),
                ),
                (
                    'keywords of photos',
                    'ix_membership_state_subject',
                    library_metadata.keyword_paths(session, project, list(range(1, 6))),
                ),
                (
                    'photos of a keyword',
                    None,
                    library_keywords.photos_of_keywords(session, [keyword], 0, 1000),
                ),
                (
                    'stored report',
                    'ix_jobs_project_recent',
                    library_report.newest_result(session, project, 'library_metadata_report'),
                ),
                (
                    'newest capture row',
                    None,
                    library_report.newest_capture_key(session, project),
                ),
                (
                    'camera groups of photos',
                    None,
                    library_report.photo_groups(session, project),
                ),
                (
                    'camera groups of photos under a view',
                    'pk_photo_state',
                    library_report.photo_groups(session, project, ['s.trashed_at IS NULL']),
                ),
                (
                    'camera groups of videos',
                    None,
                    library_report.video_groups(session, project),
                ),
                (
                    'read keyword page',
                    None,
                    library_keywords.read_keywords_page(session, project, 0, 1000),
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


async def test_the_report_bounds_every_statement_of_its_transaction(library) -> None:
    _conn, project, _track, _keyword = library
    async with async_session_factory()() as session, project_tx(session, project):
        await library_report.set_report_timeout(session)
        shown = (await session.execute(text('SHOW statement_timeout'))).scalar_one()
    assert shown == '2min'
