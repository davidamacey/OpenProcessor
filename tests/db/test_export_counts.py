"""The export's readiness counts on a real database (pending the wave run).

A project of 20,000 photos with one item each, half validated, five classes (``seed_items``);
``ANALYZE`` runs in the seed and no planner option is set. The values are compared with a count
over ``item_state``; the plan tests (pattern of ``test_events_cursor.py``) read ``EXPLAIN``: the
unfiltered count reads the summary and never ``item_state``, the unlabeled-object count reads the
partial review index and the photo index with no sequential scan of ``item_state``.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _item_read_support import new_project, seed_items
from sqlalchemy import text
from sqlalchemy.dialects import postgresql

from src.db.repos import export_counts as repo
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PHOTOS = 20_000
UNLABELED_PHOTOS = 2_000


@pytest.fixture(scope='module')
def world(pg_env: Any) -> tuple[Any, uuid.UUID]:
    """The project, with an unclassed second item on each of the first photos."""
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        seed_items(conn, project, PHOTOS)
        conn.execute(
            'INSERT INTO items (project_id, photo_key, crop_id) '
            'SELECT project_id, photo_key, gen_random_uuid() FROM photos '
            'WHERE project_id = %s ORDER BY photo_key LIMIT %s',
            (project, UNLABELED_PHOTOS),
        )
        conn.execute(
            'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, '
            'geometry_source, geometry_revision, class_validated, region_revision, created_at, '
            'updated_at) SELECT i.item_key, i.project_id, i.photo_key, i.crop_id, %s, 0.5, 2, '
            "'detector', 0, false, 0, now(), now() FROM items i WHERE i.project_id = %s "
            'AND NOT EXISTS (SELECT 1 FROM item_state s WHERE s.item_key = i.item_key)',
            ('{0,0,1,1}', project),
        )
        conn.execute('ANALYZE item_state')
    return pg_env, project


def _scalar(pg: Any, sql: str, *params: Any) -> Any:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(sql, params).fetchone()[0]  # type: ignore[index]


def _plan(pg: Any, statement: Any) -> str:
    sql = statement.compile(dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True})
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return '\n'.join(r[0] for r in conn.execute(f'EXPLAIN {sql}'))


@pytest.mark.asyncio
async def test_the_unfiltered_count_is_the_validated_items_not_set_aside(world: Any) -> None:
    pg, project = world
    truth = _scalar(
        pg,
        'SELECT count(*) FROM item_state WHERE project_id = %s AND class_validated AND NOT excluded',
        project,
    )
    async with async_session_factory()() as session, project_tx(session, project):
        total = await repo.count_exportable(session, project)
    assert (total.n, total.capped) == (truth, False)
    assert truth > 0


@pytest.mark.asyncio
async def test_validated_counts_per_class_match_the_items(world: Any) -> None:
    pg, project = world
    async with async_session_factory()() as session, project_tx(session, project):
        validated, test = await repo.validated_counts_per_class(session, project, [0, 1, 99])
    for class_id in (0, 1):
        truth = _scalar(
            pg,
            'SELECT count(*) FROM item_state WHERE project_id = %s AND class_validated '
            'AND NOT excluded AND class_id = %s',
            project,
            class_id,
        )
        assert validated[class_id] == truth > 0
    assert validated[99] == test[99] == 0
    assert test == {0: 0, 1: 0, 99: 0}  # the seed holds nothing out


@pytest.mark.asyncio
async def test_unlabeled_objects_are_counted_on_photos_that_hold_an_exportable_item(
    world: Any,
) -> None:
    pg, project = world
    truth = _scalar(
        pg,
        'SELECT count(*) FROM item_state u WHERE u.project_id = %s AND u.class_id IS NULL '
        'AND EXISTS (SELECT 1 FROM item_state v WHERE v.photo_key = u.photo_key '
        'AND v.class_validated AND NOT v.excluded)',
        project,
    )
    async with async_session_factory()() as session, project_tx(session, project):
        total = await repo.unlabeled_on_exportable(session, project)
    assert (total.n, total.capped) == (truth, False)
    assert 0 < truth < UNLABELED_PHOTOS  # photos without a validated item do not count


@pytest.mark.asyncio
async def test_the_unlabeled_count_stops_at_its_cap(world: Any) -> None:
    _pg, project = world
    async with async_session_factory()() as session, project_tx(session, project):
        total = await repo.unlabeled_on_exportable(session, project, cap=10)
    assert (total.n, total.capped) == (10, True)


def test_the_unfiltered_count_reads_the_summary_and_never_item_state(world: Any) -> None:
    pg, project = world
    plan = _plan(pg, repo.EXPORTABLE_SUMMARY_SQL.bindparams(project=project))
    assert 'sum_items' in plan, plan
    assert 'item_state' not in plan, plan


def test_the_unlabeled_count_reads_indexes_and_never_scans_item_state(world: Any) -> None:
    pg, project = world
    statement = text(repo.unlabeled_on_exportable_sql()).bindparams(project=project, limit=10_001)
    plan = _plan(pg, statement)
    assert 'Seq Scan on item_state' not in plan, plan
    assert 'ix_item_state_photo_rank' in plan, plan
