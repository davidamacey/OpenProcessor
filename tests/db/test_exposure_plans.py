"""Plans of the exposure statements (pending the wave run: needs PostgreSQL 18 and a library of 100,000 photos).

X1 (the upsert of ``mark_shown`` and ``mark_opened``) is arbitrated by the primary key of ``photo_exposure``.
X2 (``unseen_candidates``) walks ``ix_photo_state_taken`` once per year and probes the primary key of
``photo_exposure`` for each candidate, with no sequential scan of ``photo_state`` at the seeded scale; its rows
hold no photo shown or opened since the cutoff and spread over the years.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING

import _library_query_seed as seed
import pytest
from _site_plan import capturing, check_captured, connect, undone_session
from fixtures.seed_cache import Seed, seed_handle
from test_memory_plans import LARGE

from src.config.project_context import bind_project
from src.db.queries.library_filter.visibility import visibility_clause
from src.db.repos import photo_exposure as repo
from src.db.session import async_session_factory, project_tx
from src.services.library.memories.eligibility import eligibility
from src.services.projects.records import record_from_row
from src.services.projects.store import get_row


if TYPE_CHECKING:
    import psycopg


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

NOW = dt.datetime(2026, 11, 27, 12, 0, tzinfo=dt.UTC)
CUTOFF = NOW - dt.timedelta(days=365)
BEFORE = dt.datetime.fromisoformat('2025-01-01T00:00:00')
PER_YEAR = 10
YEARS = 7
ARBITER = 'pk_photo_exposure'


def _extras(conn: psycopg.Connection, handle: dict[str, str]) -> dict[str, str]:
    project = uuid.UUID(handle['project'])
    with seed.seed.unchecked_loading(conn):
        # every third photo was opened lately, every seventh shown long ago: those two groups differ
        conn.execute(
            'INSERT INTO photo_exposure (photo_key, project_id, last_opened_at, opened_count, '
            'last_shown_at, shown_count) '
            'SELECT photo_key, project_id, '
            'CASE WHEN photo_key %% 3 = 0 THEN %s END, (photo_key %% 3 = 0)::int, '
            'CASE WHEN photo_key %% 7 = 0 THEN %s END, (photo_key %% 7 = 0)::int '
            'FROM photos WHERE project_id = %s AND (photo_key %% 3 = 0 OR photo_key %% 7 = 0)',
            (NOW - dt.timedelta(days=3), NOW - dt.timedelta(days=900), project),
        )
    seed.seed.vacuum(conn, 'photo_exposure')
    return handle


PG_SEED = Seed(_extras, on=seed.LIBRARY_QUERY_SEED)


@pytest.fixture(scope='module')
def library(pg):
    project = uuid.UUID(seed_handle(pg, PG_SEED)['project'])
    with connect(pg) as conn:
        yield conn, project


async def test_the_exposure_statements_name_their_index_and_scan_no_large_table(library) -> None:
    conn, project = library
    with capturing() as capture:
        ((slug,),) = conn.execute('SELECT slug FROM projects WHERE id = %s', (project,)).fetchall()
        with bind_project(record_from_row(await get_row(slug))):
            async with async_session_factory()() as session:
                e = await eligibility(session, project)
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 200',
                (project,),
            ).fetchall()
        ]
        async with undone_session(project) as session:
            await capture.read('mark shown', ARBITER, repo.mark_shown(session, project, keys, NOW))
            await capture.read(
                'mark opened', ARBITER, repo.mark_opened(session, project, keys, NOW)
            )
            await capture.read(
                'unseen candidates',
                ['ix_photo_state_taken', ARBITER],
                repo.unseen_candidates(
                    session, project, BEFORE, CUTOFF, e.where, e.params, PER_YEAR, YEARS
                ),
            )
    check_captured(conn, capture, project=project, large=LARGE)


async def test_unseen_candidates_hold_nothing_recent_and_spread_over_the_years(library) -> None:
    conn, project = library
    async with async_session_factory()() as session, project_tx(session, project):
        found = await repo.unseen_candidates(
            session, project, BEFORE, CUTOFF, [visibility_clause('default')], {}, PER_YEAR, YEARS
        )
    assert found
    assert len(found) <= PER_YEAR * YEARS
    rows = conn.execute(
        'SELECT s.photo_key, extract(year FROM s.taken_local)::int, x.last_opened_at '
        'FROM photo_state s LEFT JOIN photo_exposure x ON x.photo_key = s.photo_key '
        'WHERE s.photo_key = ANY(%s)',
        (found,),
    ).fetchall()
    assert not [r for r in rows if r[2] is not None and r[2] >= CUTOFF]
    years = {r[1] for r in rows}
    assert len(years) > 1
    assert all(y < 2025 for y in years)
    assert max(sum(1 for r in rows if r[1] == y) for y in years) <= PER_YEAR
