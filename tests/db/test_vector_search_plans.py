"""Plans of the vector-search catalogue read and the near-duplicate neighbour statement (needs PostgreSQL 18).

Run for real on a session in ``project_tx`` over the search world (100,000 items with a vector for four in five
beside another project's) and explained as the application role: the index lists come from the catalogue alone,
and the item neighbours of a set of keys stand on the project's vectors by key and on the items of the partition
by ``ix_item_state_photo_rank``, never on a sequential scan of the vector table or ``item_state``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _site_plan import assert_plan, connect, run_real
from _vector_world import WORLD_TABLES, search_world_seed
from fixtures.seed_cache import Seed

from src.db.repos import vector_search
from src.domain.embedding_spaces import Target


if TYPE_CHECKING:
    import psycopg

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _seed(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    return search_world_seed(conn)


PG_SEED = Seed(_seed, defer_foreign_keys=WORLD_TABLES)


@pytest.fixture
def conn(pg):
    with connect(pg) as c:
        yield c


def test_the_index_lists_are_one_catalogue_read(conn, search_world) -> None:
    table = search_world.item_space.vector_table
    found, plans = run_real(
        conn, search_world.project, lambda s: vector_search.index_lists(s, table)
    )
    assert found is None or found > 0
    assert 'pg_class' in plans[0], plans[0]
    assert 'index' in vector_search.INDEX_LISTS_SQL.lower()
    assert_plan(
        plans[0],
        never_scanned=(
            'item_state',
            'items',
        ),
    )


@pytest.mark.parametrize('same_class', [False, True])
def test_the_item_neighbours_of_keys_stand_on_the_partition_and_the_vector_keys(
    conn, search_world, same_class
) -> None:
    table = search_world.item_space.vector_table
    rows = conn.execute(
        'SELECT item_key, photo_key FROM item_state WHERE project_id = %s ORDER BY item_key '
        'OFFSET 20000 LIMIT 200',
        (search_world.project,),
    ).fetchall()
    keys = [r[0] for r in rows[:5] if r[0] % 5 != 0]
    scope = [r[1] for r in rows]
    found, plans = run_real(
        conn,
        search_world.project,
        lambda s: vector_search.knn_by_keys(
            s,
            search_world.project,
            table=table,
            keys=keys,
            k=3,
            target=Target.ITEM,
            scope=scope,
            same_class=same_class,
        ),
    )
    assert found
    assert 'knn_project' in vector_search.knn_item_sql(table, same_class=same_class)
    assert 'ix_item_state_photo_rank' in plans[0], plans[0]
    assert_plan(
        plans[0],
        never_scanned=(
            table.split('.', 1)[1],
            'item_state',
        ),
    )
