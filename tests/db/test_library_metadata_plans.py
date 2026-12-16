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
import uuid
from typing import TYPE_CHECKING, Any

import _library_seed as seed
import pytest
from _site_plan import capturing, check_captured, connect, undone_session
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import text

from src.db.repos import library_keywords, library_metadata, library_report
from src.db.session import async_session_factory, project_tx
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query


if TYPE_CHECKING:
    import psycopg


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {'photos', 'photo_state', 'photo_capture', 'media_tracks', 'media_track_points'}


def _extras(conn: psycopg.Connection, handle: dict[str, str]) -> dict[str, str]:
    project = uuid.UUID(handle['project'])
    conn.execute(
        'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, finished_at) '
        "SELECT %s, CASE WHEN n %% 3 = 0 THEN 'library_metadata_report' ELSE 'library_scan' END, "
        "'library', 'completed', interval '1 hour', 'plan-test', now() FROM generate_series(1, 3000) n",
        (project,),
    )
    conn.execute('ANALYZE jobs')
    return handle


PG_SEED = Seed(_extras, on=seed.LIBRARY_SEED)


@pytest.fixture(scope='module')
def library(pg):
    project = uuid.UUID(seed_handle(pg, PG_SEED)['project'])
    with connect(pg) as conn:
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


async def test_every_statement_names_its_index_and_scans_no_large_table(library) -> None:
    conn, project, track, keyword = library
    track_key, track_id, start = track
    with capturing() as recorder:
        async with undone_session(project) as session:
            scope = await query.library_scope(session, project)
            spec = query.ListSpec
            steps: list[tuple[str, str | list[str] | None, Any]] = [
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
                    'ix_photo_capture_project_key',
                    library_report.photo_groups(session, project),
                ),
                (
                    'camera groups of photos under a view',
                    'pk_photo_state',
                    library_report.photo_groups(session, project, ['s.trashed_at IS NULL']),
                ),
                (
                    'camera groups of videos',
                    ['ix_library_videos_size', 'pk_photo_state'],
                    library_report.video_groups(session, project),
                ),
                (
                    'read keyword page',
                    None,
                    library_keywords.read_keywords_page(session, project, 0, 1000),
                ),
            ]
            for name, index, call in steps:
                recorder.step(name, index)
                await call
    check_captured(conn, recorder, project=project, large=LARGE)


async def test_the_report_bounds_every_statement_of_its_transaction(library) -> None:
    _conn, project, _track, _keyword = library
    async with async_session_factory()() as session, project_tx(session, project):
        await library_report.set_report_timeout(session)
        shown = (await session.execute(text('SHOW statement_timeout'))).scalar_one()
    assert shown == '2min'
