"""Plans of the ingest-policy preview read (lane S9e-ii; pending the wave run: needs PostgreSQL 18).

``preview_rows`` walks the project's photos in key order (``ix_photos_project_photo``) and each photo's items
in rank order (``ix_item_state_photo_rank``), probes the vector table and the gap list by their primary keys
per item, and stops at ``max_items`` rows. At library size (``_vector_world``'s project of 100,000 items with
vectors beside another project's rows, analysed, no planner option set) the plan holds no sequential scan of
``photos``, ``item_state`` or the vector table. With ``OP_CH2_SEED_PROJECT`` the gate's project is read as
it is.
"""

from __future__ import annotations

import asyncio
import os
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import PlanSession
from _vector_world import WORLD_TABLES, _More, search_world_seed
from fixtures.seed_cache import Seed

from src.db.repos.policy_preview_reads import preview_rows


if TYPE_CHECKING:
    from _vector_world import World
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_vector_world']
pytestmark = pytest.mark.db


def _seed(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    return search_world_seed(conn)


PG_SEED = Seed(_seed, defer_foreign_keys=WORLD_TABLES)


SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
MAX_ITEMS = 100_000
"""The route's cap: the read must be cheap at the cap, not only for a short page."""


@pytest.fixture(scope='module')
def planner(pg: PgDatabase, request: pytest.FixtureRequest) -> Any:
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT p.id, s.id, s.vector_table FROM projects p LEFT JOIN embedding_spaces s '
                "ON s.project_id = p.id AND s.target = 'item' AND s.role = 'primary' "
                'WHERE p.slug = %s',
                (SEED_PROJECT,),
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            yield conn, row[0], row[1], row[2]
            return
        world: World = request.getfixturevalue('search_world')
        yield conn, world.project, world.item_space.id, world.item_space.vector_table


class _Session(PlanSession):
    async def execute(self, statement: Any, params: Any = None) -> Any:
        return _More(await super().execute(statement, params))


def _read(conn: psycopg.Connection[Any], project: Any, space: Any, table: Any, n: int) -> Any:
    session = _Session(conn)
    try:
        rows = asyncio.run(
            preview_rows(session, project, max_items=n, space_id=space, vector_table=table)
        )
    finally:
        conn.execute('ROLLBACK')
    return rows, session.plans


@pytest.mark.parametrize('n', [50, MAX_ITEMS])
def test_the_preview_walks_photos_by_key_and_reads_no_table_in_full(planner: Any, n: int) -> None:
    conn, project, space, table = planner
    rows, plans = _read(conn, project, space, table, n)
    if not SEED_PROJECT:
        assert len(rows) == n
    plan = plans[0]
    for name in ('photos', 'item_state', table.split('.', 1)[-1] if table else ''):
        if name:
            assert f'Seq Scan on {name}' not in plan, plan
    assert 'ix_photos_project_photo' in plan, plan
    if table:
        assert f'{table.split(".", 1)[-1]}_pkey' in plan, plan
