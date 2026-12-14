"""The erasure job rows and the vector deletes.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour and the tables ``_library_extras_seed`` fills.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, some

from src.db.repos import erasure


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']


async def test_an_erasure_job_is_opened_and_read_by_its_job_and_project(library) -> None:
    conn, project = library
    job = conn.execute(
        'SELECT id FROM jobs WHERE project_id = %s ORDER BY id LIMIT 1', (project,)
    ).fetchone()[0]
    st = await captured(
        lambda s: erasure.open_job(s, job, project, 'photo', photo_keys=[1, 2, 3]), project
    )
    check(conn, st[:1], project, never_scanned=('erasure_jobs',))
    st = await captured(lambda s: erasure.job_entity_key(s, job, project), project)
    check(conn, st, project, never_scanned=('erasure_jobs',), count=1)
    st = await captured(lambda s: erasure.job_rows(s, job), project)
    check(conn, st, project, never_scanned=('erasure_jobs',), count=1)


async def test_the_vector_deletes_are_by_the_subject_keys(library) -> None:
    conn, project = library
    table = conn.execute(
        'SELECT vector_table FROM embedding_spaces WHERE project_id = %s LIMIT 1', (project,)
    ).fetchone()
    assert table, 'the library holds no embedding space'
    keys = some(conn, project, 'item_key', 'items', 20)
    statement = f'DELETE FROM {table[0]} WHERE project_id = :project AND subject_key = ANY(:keys)'  # nosec B608
    st = await captured(
        lambda s: erasure.delete_vectors(
            s, [(statement.replace(':project', "'" + str(project) + "'::uuid"), keys)]
        ),
        project,
    )
    check(conn, st, project)
