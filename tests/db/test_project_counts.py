"""The project totals on a real database (pending the wave run: needs PostgreSQL 18).

``project_totals`` reads three summary views for many projects at once. The values are compared
with the rows the seed wrote; the views add the deltas not yet compacted, and row security (the
views are ``security_invoker``) gives a ``project_tx`` read its own project only.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _item_read_support import fill_item_summary, new_project, seed_items

from src.db.repos.project_counts import ProjectTotals, project_totals
from src.db.session import async_session_factory, deployment_tx, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

ROWS = 400


def _seed(conn: psycopg.Connection[Any], rows: int) -> uuid.UUID:
    project = new_project(conn)
    seed_items(conn, project, rows)
    conn.execute(
        'INSERT INTO sum_photos (project_id, source, located, n) VALUES (%s, %s, true, %s), '
        "(%s, 'camera', false, %s)",
        (project, 'gps', 3, project, rows - 3),
    )
    conn.execute(
        'INSERT INTO sum_region (project_id, class_id, region_status, region_validated, '
        "region_verifier, n) VALUES (%s, 0, 'pending_detection', false, '', 11), "
        "(%s, 1, 'pending_detection', false, '', 4), (%s, 0, 'pending_verification', false, '', 6), "
        "(%s, 0, 'accepted', true, 'human', 99)",
        (project, project, project, project),
    )
    return project


def _truth(conn: psycopg.Connection[Any], project: uuid.UUID, sql: str) -> int:
    return int(conn.execute(sql, (project,)).fetchone()[0])  # type: ignore[index]


@pytest.fixture
def world(pg: Any) -> tuple[Any, uuid.UUID, uuid.UUID]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        first, second = _seed(conn, ROWS), _seed(conn, ROWS // 2)
        conn.execute(
            'UPDATE item_state SET holdout = true WHERE item_key IN '
            '(SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key LIMIT 9)',
            (first,),
        )
        fill_item_summary(conn, first)
    return pg, first, second


@pytest.mark.asyncio
async def test_the_totals_equal_the_rows_of_each_project_beside_the_other(world: Any) -> None:
    pg, first, second = world
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        validated = _truth(
            conn,
            first,
            'SELECT count(*) FROM item_state WHERE project_id = %s AND class_validated',
        )
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        totals = await project_totals(session, [first, second])
    assert totals[first] == ProjectTotals(
        images=ROWS,
        items=ROWS,
        validated=validated,
        holdout=9,
        pending_detection=15,
        pending_verification=6,
    )
    assert (totals[second].items, totals[second].images, totals[second].holdout) == (
        ROWS // 2,
        ROWS // 2,
        0,
    )
    assert validated > 0


@pytest.mark.asyncio
async def test_deltas_not_yet_compacted_are_counted(world: Any) -> None:
    pg, first, _ = world
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO sum_deltas (project_id, kind, source, class_id, class_source, label_source, '
            "class_validated, excluded, holdout, n) VALUES (%s, 1, 'camera', 0, '', '', true, false, "
            'true, 5)',
            (first,),
        )
        conn.execute(
            "INSERT INTO sum_deltas (project_id, kind, source, located, n) VALUES (%s, 5, 'camera', "
            'false, 2)',
            (first,),
        )
        conn.execute(
            'INSERT INTO sum_deltas (project_id, kind, class_id, region_status, region_validated, '
            "region_verifier, n) VALUES (%s, 3, 0, 'pending_detection', false, '', -4)",
            (first,),
        )
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        total = (await project_totals(session, [first]))[first]
    assert (total.items, total.holdout, total.images, total.pending_detection) == (
        ROWS + 5,
        9 + 5,
        ROWS + 2,
        11,
    )


@pytest.mark.asyncio
async def test_a_project_scoped_read_sees_only_its_own_project(world: Any) -> None:
    _, first, second = world
    async with async_session_factory()() as session, project_tx(session, first):
        totals = await project_totals(session, [first, second])
    assert totals[first].items == ROWS
    assert totals[second] == ProjectTotals(0, 0, 0, 0, 0, 0)


@pytest.mark.asyncio
async def test_a_project_with_no_summary_rows_counts_zero(pg: Any) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        empty = new_project(conn)
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        assert (await project_totals(session, [empty]))[empty] == ProjectTotals(0, 0, 0, 0, 0, 0)
