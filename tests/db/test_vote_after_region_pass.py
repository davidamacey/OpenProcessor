"""A reading written by the normal region pass, with no re-read, leads to a vote.

Nothing on the write path says that a reading exists: the minute sweep finds it as the highest key of
the stored readings, notes it, and starts ``region_text_vote`` once the mark has stayed put. Items
the region stage still owes hold the vote back. Pending the wave run: needs PostgreSQL.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from typing import Any

import psycopg
import pytest
from _storage_seed import analyser, detection, item, photo

from src.db.repos import config as config_repo
from src.db.repos.region_results import NewBox, RegionItemResult, prepare_region_write
from src.db.session import async_session_factory, project_tx
from src.services.periodic import region_text_vote
from src.services.periodic.runner import run_periodic
from src.services.record.apply import apply
from src.services.record.context import fold_context


pytest_plugins = ['_records_world']
pytestmark = [
    pytest.mark.db,
    pytest.mark.usefixtures('bound_async_engine', 'active_profile', 'job_env', 'producer', 'wakes'),
]

BOX = (0.2, 0.2, 0.4, 0.4)


@pytest.fixture
def active_profile(world: uuid.UUID) -> None:
    """An active region profile: the fold refuses a stored reading under a project without one."""

    async def activate() -> None:
        async with async_session_factory()() as session, project_tx(session, world):
            doc = await config_repo.save_config(
                session,
                project_id=world,
                kind='region_profile',
                name='texts',
                body={'text_reader': 'ocr', 'text_uppercase': True, 'text_charset': '[A-Z0-9]'},
                expected_revision=None,
            )
            await config_repo.activate(
                session,
                project_id=world,
                axis='detection_profile',
                config_id=doc.id,
                revision=doc.revision,
                expected_active=None,
            )

    asyncio.run(activate())


@pytest.fixture
def seeded(pg_env: Any, world: uuid.UUID) -> tuple[uuid.UUID, int, int, int]:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        det = analyser(conn, name='primary')
        reader = analyser(conn, kind='text_reader', name='ocr')
        photo_key = photo(conn, world, 'p0')
        item_key = item(conn, world, photo_key, 'i0')
        detection(conn, world, photo_key, item_key, det)
    return world, item_key, det, reader


async def region_pass(project: uuid.UUID, item_key: int, det: int, reader: int) -> None:
    """The write the region worker makes for one item: a box with its reading."""
    texts = [{'reader': 'ocr', 'analyser_id': reader, 'text': 'AB12CD', 'confidence': 0.9}]
    async with async_session_factory()() as session, project_tx(session, project):
        prepared = await prepare_region_write(
            session, [RegionItemResult(item_key, det, [NewBox(BOX, 'accepted', texts=texts)])]
        )
        await apply(
            session,
            project,
            results=prepared.writes,
            item_keys=prepared.item_keys,
            context=await fold_context(session, project),
        )


def vote_jobs(pg: Any, project: uuid.UUID) -> list[str]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            "SELECT kind FROM jobs WHERE project_id = %s AND kind = 'region_text_vote'", (project,)
        ).fetchall()
    return [kind for (kind,) in rows]


def sweep(*, later_s: int = 0) -> object:
    now = dt.datetime.now(dt.UTC) + dt.timedelta(seconds=later_s)
    return run_periodic('region_text_vote', region_text_vote.tick(now=now))


def test_a_region_pass_reading_is_voted_without_a_re_read(pg_env: Any, seeded: Any) -> None:
    project, item_key, det, reader = seeded
    asyncio.run(region_pass(project, item_key, det, reader))
    sweep()
    assert vote_jobs(pg_env, project) == []  # noted, not yet settled
    sweep(later_s=60)
    assert vote_jobs(pg_env, project) == ['region_text_vote']


def test_a_reading_waits_while_an_item_is_still_pending(pg_env: Any, seeded: Any) -> None:
    project, item_key, det, reader = seeded
    asyncio.run(region_pass(project, item_key, det, reader))
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO item_region_results (item_key, project_id, analyser_id, status) '
            "VALUES (%s, %s, %s, 'pending_verification') "
            'ON CONFLICT (item_key) DO UPDATE SET status = excluded.status',
            (item_key, project, det),
        )
    sweep()
    sweep(later_s=60)
    assert vote_jobs(pg_env, project) == []
