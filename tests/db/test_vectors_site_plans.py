"""Plans of the vector writers of ``vectors`` as the application role (needs PostgreSQL 18).

Each function runs for real on a session in ``project_tx`` over the search world (100,000 items, boxes and their
vectors beside another project's) and the plan of each statement it sent is read as the application role: the box
revisions are probed by key, the staged rows are inserted into the vector table, the deletes read the vector table's
primary key (and the boxes of items by ``uq_region_boxes_item_box``), never the table in full.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _app_plan import APP_ROLE
from _site_plan import assert_plan, connect, plan_of, run_real
from _vector_world import WORLD_TABLES, search_world_seed
from fixtures.seed_cache import Seed
from sqlalchemy import text

from src.db.repos import vectors


if TYPE_CHECKING:
    import psycopg

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _seed(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    return search_world_seed(conn)


PG_SEED = Seed(_seed, defer_foreign_keys=WORLD_TABLES)


def _lock_key(table: str) -> int:
    return int(table.split('.', 1)[1].split('_', maxsplit=1)[0].removeprefix('v'))


@pytest.fixture
def conn(pg):
    with connect(pg) as c:
        yield c


def test_box_vectors_are_staged_and_moved_into_their_table_by_key(conn, search_world) -> None:
    space = search_world.box_space
    boxes = [
        r[0]
        for r in conn.execute(
            'SELECT box_key FROM box_state WHERE project_id = %s AND box_key %% 5 = 0 '
            'ORDER BY box_key LIMIT 5',
            (search_world.project,),
        )
    ]
    rows = [(key, [0.01 * (n + 1)] * search_world.dim) for n, key in enumerate(boxes)]
    written, plans = run_real(
        conn,
        search_world.project,
        lambda s: vectors.replace_box_vectors(s, search_world.project, space.space_key, rows),
    )
    assert written == len(boxes)
    table = space.vector_table.split('.', 1)[1]
    assert any('pk_item_state' in plan for plan in plans), plans
    for plan in plans:
        assert_plan(
            plan,
            never_scanned=(
                table,
                'box_state',
                'item_state',
            ),
        )
    # the session's temporary staging table is out of reach of another connection, so the move into the table is
    # planned over a staging table of the same shape, here
    conn.execute(vectors.CREATE_STAGING.removesuffix(' ON COMMIT DROP'))
    conn.execute(f'GRANT ALL ON vector_staging TO {APP_ROLE}')
    move = plan_of(
        conn,
        text(vectors.move_staging_sql(space.vector_table)),
        {'project': search_world.project},
        project=search_world.project,
    )
    assert f'Insert on {table}' in move, move


def test_the_vectors_of_gone_subjects_are_deleted_by_the_primary_key(conn, search_world) -> None:
    space = search_world.item_space
    lock_key = _lock_key(space.vector_table)
    keys = [
        r[0]
        for r in conn.execute(
            f'SELECT subject_key FROM {space.vector_table} WHERE project_id = %s '
            'ORDER BY subject_key LIMIT 3',
            (search_world.project,),
        )
    ]
    found, plans = run_real(
        conn,
        search_world.project,
        lambda s: vectors.delete_vectors(s, lock_key, [space], keys),
    )
    assert found == len(keys)
    assert_plan(plans[0], never_scanned=(space.vector_table.split('.', 1)[1],))


def test_the_box_vectors_of_items_are_found_by_item_and_deleted_by_key(conn, search_world) -> None:
    space = search_world.box_space
    lock_key = _lock_key(space.vector_table)
    items = [
        r[0]
        for r in conn.execute(
            'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key '
            'OFFSET 40000 LIMIT 3',
            (search_world.project,),
        )
    ]
    found, plans = run_real(
        conn,
        search_world.project,
        lambda s: vectors.delete_box_vectors_of_items(s, lock_key, [space], items),
    )
    assert found >= 0
    assert_plan(
        plans[0],
        never_scanned=(
            space.vector_table.split('.', 1)[1],
            'region_boxes',
        ),
    )
