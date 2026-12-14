"""The ingest source definitions, their scan state and their files.

Each statement is captured from the function that sends it (``_site_plan.captured_sync``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour and the tables ``_library_extras_seed`` fills.
"""

from __future__ import annotations

import uuid

import pytest
from _site_plan import LIBRARY_SEED, app_engine, captured_sync, check, library

from src.db.repos import ingest_sources


pytestmark = [pytest.mark.db]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'app_engine', 'library']


def _source(conn, project):
    return conn.execute(
        'SELECT id FROM ingest_sources WHERE project_id = %s ORDER BY created_at, id LIMIT 1',
        (project,),
    ).fetchone()[0]


def test_a_source_is_read_by_name_and_listed_by_project(library, app_engine) -> None:
    conn, project = library
    for call in (
        lambda s: ingest_sources.get_by_name(s, project, 'source-1'),
        lambda s: ingest_sources.list_for_project(s, project),
    ):
        st = captured_sync(app_engine, call, project)
        check(conn, st, project, count=1)


def test_a_source_definition_and_scan_state_are_by_the_primary_key(library, app_engine) -> None:
    conn, project = library
    source = _source(conn, project)
    for call in (
        lambda s: ingest_sources.update_definition(s, source, enabled=True),
        lambda s: ingest_sources.state_get(s, source, 'k'),
        lambda s: ingest_sources.state_add(s, source, {'k': 1}),
        lambda s: ingest_sources.delete_source(s, source),
    ):
        st = captured_sync(app_engine, call, project)
        check(conn, st[:1], project, never_scanned=('ingest_sources',), small=True)


def test_the_claims_retries_and_requeues_of_the_files_use_the_source_indexes(
    library, app_engine
) -> None:
    conn, project = library
    source = _source(conn, project)
    for call, index in (
        (lambda s: ingest_sources.release_claims(s, source), 'ix_ingest_source_files_image'),
        (lambda s: ingest_sources.retry_dead(s, source), 'ix_ingest_source_files_failed'),
        (lambda s: ingest_sources.requeue_all(s, source), 'pk_ingest_source_files'),
    ):
        st = captured_sync(app_engine, call, project)
        check(
            conn,
            st,
            project,
            never_scanned=('ingest_source_files',),
            indexes=(index,),
            count=1,
        )


def test_the_failures_of_a_run_are_a_page_and_a_count_of_the_job_index(library, app_engine) -> None:
    conn, project = library
    source = _source(conn, project)
    st = captured_sync(
        app_engine,
        lambda s: ingest_sources.failures(s, source, uuid.uuid4(), after=None, limit=50),
        project,
    )
    check(
        conn,
        st,
        project,
        never_scanned=('ingest_source_files',),
        indexes=('ix_ingest_source_files_job_id',),
        count=2,
    )
