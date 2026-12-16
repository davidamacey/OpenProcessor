"""Plans of the featured photos' statements (pending the wave run: needs PostgreSQL 18 and a library of
100,000 photos with a year of featured days).

Every statement of ``featured_reads`` is captured from the code that runs it, then planned as the application
role under row-level security with the planner at its defaults: the plan must name the index of the statement and hold no sequential
scan of a large table. The candidate read walks ``ix_photo_state_taken`` from the newest photo of an earlier
year and stops at its bound; the 90-day read, the day's read and the write use the primary key of
``featured_log``.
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
from src.db.repos import featured_reads as reads
from src.db.session import async_session_factory, project_tx
from src.services.library.memories.eligibility import eligibility
from src.services.projects.records import record_from_row
from src.services.projects.store import get_row


if TYPE_CHECKING:
    import psycopg


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

DAYS = 400
PER_DAY = 6
TODAY = dt.date(2026, 6, 4)
LIMIT = 1_500
ARBITER = 'pk_featured_log'


def _extras(conn: psycopg.Connection, handle: dict[str, str]) -> dict[str, str]:
    project = uuid.UUID(handle['project'])
    with seed.seed.unchecked_loading(conn):
        conn.execute(
            'INSERT INTO featured_log (project_id, featured_on, photo_key) '
            "SELECT p.project_id, DATE '2025-01-01' + (row_number() OVER (ORDER BY p.photo_key) "
            '/ %s)::int, p.photo_key FROM photos p WHERE p.project_id = %s '
            'ORDER BY p.photo_key LIMIT %s',
            (PER_DAY, project, DAYS * PER_DAY),
        )
    seed.seed.vacuum(conn, 'featured_log')
    return handle


PG_SEED = Seed(_extras, on=seed.LIBRARY_QUERY_SEED)


@pytest.fixture(scope='module')
def library(pg):
    project = uuid.UUID(seed_handle(pg, PG_SEED)['project'])
    with connect(pg) as conn:
        yield conn, project


async def test_every_featured_statement_names_its_index_and_scans_no_large_table(library) -> None:
    conn, project = library
    with capturing() as capture:
        ((slug,),) = conn.execute('SELECT slug FROM projects WHERE id = %s', (project,)).fetchall()
        with bind_project(record_from_row(await get_row(slug))):
            async with async_session_factory()() as session:
                e = await eligibility(session, project)
        before = dt.datetime.combine(dt.date(TODAY.year, 1, 1), dt.time.min)
        first_photos = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM featured_log WHERE project_id = %s '
                'ORDER BY featured_on, photo_key LIMIT %s',
                (project, PER_DAY),
            ).fetchall()
        ]
        async with undone_session(project) as session:
            await capture.read(
                'candidate photos',
                'ix_photo_state_taken',
                reads.candidate_photos(session, project, before, e.where, e.params, LIMIT),
            )
            await capture.read(
                'recent photos',
                ARBITER,
                reads.recent_photos(session, project, TODAY - dt.timedelta(days=90), TODAY),
            )
            await capture.read(
                'photos of a day', ARBITER, reads.photos_of_day(session, project, TODAY)
            )
            # the first day of the fixture: its rows exist, so the statement adds nothing
            await capture.read(
                'add picks',
                ARBITER,
                reads.add_picks(session, project, dt.date(2025, 1, 1), first_photos),
            )
    check_captured(conn, capture, project=project, large=LARGE)
    assert 'featured_log' not in LARGE  # a year of picks, six a day: small, read by its key
    assert 'featured_log' not in LARGE  # a year of picks, six a day: small, read by its key


async def test_a_featured_read_never_returns_another_projects_rows(library) -> None:
    _conn, project = library
    first, last = dt.date(2025, 1, 1), dt.date(2030, 1, 1)
    async with async_session_factory()() as session, project_tx(session, project):
        mine = await reads.recent_photos(session, project, first, last)
        other = await reads.recent_photos(session, uuid.uuid4(), first, last)
    assert mine
    assert other == set()
