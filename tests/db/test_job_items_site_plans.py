"""The ids of a job.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour and the tables ``_library_extras_seed`` fills.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library

from src.db.repos import job_items


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']


def _job(conn):
    return conn.execute(
        'SELECT job_id FROM job_items GROUP BY job_id ORDER BY job_id LIMIT 1'
    ).fetchone()[0]


async def test_the_ids_of_a_job_are_stored_in_multi_row_inserts(library) -> None:
    conn, project = library
    job = conn.execute(
        'SELECT id FROM jobs WHERE project_id = %s ORDER BY id DESC LIMIT 1', (project,)
    ).fetchone()[0]
    st = await captured(
        lambda s: job_items.add_items(s, job, [f'plan-{n}' for n in range(200)]), project
    )
    check(conn, st, project, never_scanned=('job_items',))


async def test_a_page_of_the_ids_of_a_job_is_read_by_position(library) -> None:
    conn, project = library
    job = _job(conn)
    st = await captured(lambda s: job_items.read_items(s, job, start=100, limit=500), project)
    check(conn, st, project, never_scanned=('job_items',), indexes=('pk_job_items',), count=1)
