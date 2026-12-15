"""Pending rows: the signature every writer calls, and the writers' ordering."""

from __future__ import annotations

import psycopg
import pytest
from sqlalchemy.exc import DBAPIError

from src.db.session import async_session_factory, project_tx
from src.services.near_duplicates.pending import PendingError, enqueue_keys

from .conftest import make_project


pytestmark = [pytest.mark.db, pytest.mark.asyncio]


async def _enqueue(project, level, ids, reason):
    async with async_session_factory()() as session, project_tx(session, project):
        return await enqueue_keys(session, project, level, ids, reason)


def _rows(pg, project, level='item'):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as c:
        return c.execute(
            'SELECT member_id, reason, claimed_by_job_id FROM near_dup_pending '
            'WHERE project_id = %s AND level = %s ORDER BY member_id',
            (project, level),
        ).fetchall()


async def test_one_row_per_member_and_the_newest_reason_wins(pg, project) -> None:
    assert await _enqueue(project, 'item', [2, 1, 1], 'added') == 2
    await _enqueue(project, 'item', [1], 'vector_changed')
    await _enqueue(project, 'image', [1], 'deleted')
    assert _rows(pg, project) == [(1, 'vector_changed', None), (2, 'added', None)]
    assert _rows(pg, project, 'image') == [(1, 'deleted', None)]


async def test_a_change_during_a_rescore_releases_the_claim(pg, project) -> None:
    await _enqueue(project, 'item', [1], 'added')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as c:
        made = c.execute(
            'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by) '
            "VALUES (%s, 'noop', 'jobs', 'queued', interval '1 hour', 'test') RETURNING id",
            (project,),
        ).fetchone()
        assert made is not None
        job = made[0]
        c.execute(
            'UPDATE near_dup_pending SET claimed_by_job_id = %s WHERE project_id = %s',
            (job, project),
        )
    await _enqueue(project, 'item', [1], 'boxes_changed')
    assert _rows(pg, project) == [(1, 'boxes_changed', None)]


async def test_thousands_of_members_in_one_call(pg, project) -> None:
    ids = list(range(1, 4501))
    assert await _enqueue(project, 'image', ids, 'added') == 4500
    assert len(_rows(pg, project, 'image')) == 4500


async def test_a_row_for_another_project_is_refused_by_the_scope(project) -> None:
    other = await make_project()
    async with async_session_factory()() as session, project_tx(session, project):
        with pytest.raises(DBAPIError, match='row-level security'):
            await enqueue_keys(session, other, 'item', [1], 'added')


async def test_an_unknown_level_or_reason_is_refused(project) -> None:
    with pytest.raises(PendingError):
        await _enqueue(project, 'frame', [1], 'added')
    with pytest.raises(PendingError):
        await _enqueue(project, 'item', [1], 'moved')
