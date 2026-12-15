"""The item wire's embedding states of a page are read by the vector table's primary key (pending
the wave run: needs PostgreSQL 18).

On ``search_world`` (100,000 items with a vector for all but every fifth, another project's rows
beside them, the tables analysed, no planner option set): one statement answers a page of 50 in the
item space, probing the vector table and the gap list by key and never scanning either; the states
are the filter's own (a vector wins over a stale gap, a gap says why there is none, else deferred).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _site_plan import run_pg
from _vector_world import WORLD_TABLES, World, _no_scan_of, search_world_seed
from fixtures.seed_cache import Seed

from src.db.repos.item_vector_states import ItemSpace, states_in_spaces


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _seed(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    return search_world_seed(conn)


PG_SEED = Seed(_seed, defer_foreign_keys=WORLD_TABLES)


PAGE = 50


def _page(pg: PgDatabase, world: World) -> list[int]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key '
            'OFFSET 50000 LIMIT %s',
            (world.project, PAGE),
        ).fetchall()
    return [r[0] for r in rows]


def test_a_page_is_probed_by_the_vector_and_gap_keys_in_one_statement(
    pg: PgDatabase, search_world: World
) -> None:
    keys = _page(pg, search_world)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO vector_gaps (space_id, project_id, subject_key, reason) '
            "SELECT %s, project_id, item_key, 'failed' FROM item_state WHERE project_id = %s "
            'AND item_key %% 5 = 0 ON CONFLICT DO NOTHING',
            (search_world.item_space.id, search_world.project),
        )
        conn.execute('ANALYZE vector_gaps')
    states, plans = run_pg(
        pg,
        lambda session: states_in_spaces(
            session,
            [
                ItemSpace(
                    search_world.item_space.id,
                    search_world.item_space.space_key,
                    search_world.item_space.vector_table,
                )
            ],
            keys,
        ),
    )
    [plan] = plans
    table = search_world.item_space.vector_table.split('.', 1)[1]
    assert f'using {table}_pkey' in plan, plan
    assert 'pk_vector_gaps' in plan, plan
    _no_scan_of(plans, search_world.item_space.vector_table)
    _no_scan_of(plans, 'public.vector_gaps')
    space = search_world.item_space.space_key
    assert {k: states[k][space] for k in keys} == {
        k: 'failed' if k % 5 == 0 else 'embedded' for k in keys
    }
