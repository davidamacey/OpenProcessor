"""The box stream reads the current vectors of a project's boxes in one binary ``COPY`` (lane S6b).

Pass rules: rows arrive in box-key order with the item's wire id and the box id; only boxes in the
asked states arrive; a vector stored at an older region revision than its item's is not a row; under
another project's scope nothing arrives; and the statement's plan reads the vector table by its primary
key in order, with no sort over the vectors and no scan of the table (read after ``ANALYZE`` with the
planner's own settings; the planner may sort the project's narrow box keys to merge them with that walk,
and the rate at a million vectors belongs to the speed benchmark).
"""

from __future__ import annotations

import asyncio
import re
import uuid
from typing import TYPE_CHECKING, Any

import numpy as np
import psycopg
import pytest
from _app_plan import app_explain
from _vector_world import WORLD_TABLES, search_world_seed
from fixtures.seed_cache import Seed

from src.db.repos.vector_stream import (
    BoxVectorBlock,
    box_stream_sql,
    client_side,
    stream_box_vectors,
)
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    from collections.abc import Sequence

    from _vector_world import World
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_vector_world']
NARROW_ROW_BYTES = 200  # the sorted box rows are about 31 bytes wide, a vector row 2083

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _seed(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    return search_world_seed(conn)


PG_SEED = Seed(_seed, defer_foreign_keys=WORLD_TABLES)


def _read(
    project: uuid.UUID, world: World, *, states: Sequence[str] = ('accepted',), where: str = ''
) -> list[BoxVectorBlock]:
    async def run() -> list[BoxVectorBlock]:
        async with async_session_factory()() as session, project_tx(session, project):
            return [
                block
                async for block in stream_box_vectors(
                    session,
                    project,
                    table=world.box_space.vector_table,
                    dim=world.dim,
                    states=states,
                    where=where,
                )
            ]

    return asyncio.run(run())


def _stored(pg: PgDatabase, world: World, extra: str = '') -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(
            'SELECT v.subject_key, i.crop_id, bs.box_id, CAST(v.embedding AS real[]) '
            f'FROM {world.box_space.vector_table} v '
            'JOIN box_state bs ON bs.box_key = v.subject_key '
            'JOIN item_state s ON s.item_key = bs.item_key '
            'JOIN items i ON i.item_key = s.item_key '
            f"WHERE bs.project_id = %s AND bs.state = 'accepted' AND v.input_rev = s.region_revision "
            f'{extra} ORDER BY v.subject_key',
            (world.project,),
        ).fetchall()


def test_the_stream_returns_every_current_box_vector_in_key_order(
    pg: PgDatabase, search_world: World
) -> None:
    blocks = _read(search_world.project, search_world)
    stored = _stored(pg, search_world)
    assert [k for b in blocks for k in b.keys] == [r[0] for r in stored]
    assert [c for b in blocks for c in b.crop_ids] == [r[1] for r in stored]
    assert [x for b in blocks for x in b.box_ids] == [r[2] for r in stored]
    matrix = np.concatenate([b.matrix for b in blocks])
    np.testing.assert_array_equal(matrix, np.array([r[3] for r in stored], dtype=np.float32))
    assert len(stored) > 0


def test_only_the_asked_states_arrive(pg: PgDatabase, search_world: World) -> None:
    assert _read(search_world.project, search_world, states=('false_positive',)) == []
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            "UPDATE box_state SET state = 'false_positive' WHERE project_id = %s AND box_key %% 2 = 0",
            (search_world.project,),
        )
    both = _read(search_world.project, search_world, states=('accepted', 'false_positive'))
    only = _read(search_world.project, search_world, states=('false_positive',))
    assert sum(len(b.keys) for b in both) == len(_stored_all(pg, search_world))
    assert all(k % 2 == 0 for b in only for k in b.keys)
    assert only


def _stored_all(pg: PgDatabase, world: World) -> list[Any]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(
            f'SELECT v.subject_key FROM {world.box_space.vector_table} v '
            'JOIN box_state bs ON bs.box_key = v.subject_key '
            'JOIN item_state s ON s.item_key = bs.item_key '
            'WHERE bs.project_id = %s AND v.input_rev = s.region_revision',
            (world.project,),
        ).fetchall()


def test_a_vector_of_an_older_region_revision_is_not_a_row(
    pg: PgDatabase, scratch_world: World
) -> None:
    before = sum(len(b.keys) for b in _read(scratch_world.project, scratch_world))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE item_state SET region_revision = region_revision + 1 '
            'WHERE project_id = %s AND item_key %% 2 = 0',
            (scratch_world.project,),
        )
    after = sum(len(b.keys) for b in _read(scratch_world.project, scratch_world))
    assert 0 < after < before


def test_a_where_over_the_item_keeps_the_rows_it_keeps(pg: PgDatabase, search_world: World) -> None:
    where = 's.item_key % 3 = 0'
    blocks = _read(search_world.project, search_world, where=where)
    assert [k for b in blocks for k in b.keys] == [
        r[0] for r in _stored(pg, search_world, 'AND s.item_key %% 3 = 0')
    ]


def test_under_another_projects_scope_nothing_arrives(search_world: World) -> None:
    from _vector_world import new_project

    assert _read(new_project(), search_world) == []


def test_the_statement_at_100k_boxes_reads_the_vectors_in_key_order_without_a_sort_or_a_scan(
    pg: PgDatabase, search_world: World
) -> None:
    sql = box_stream_sql(search_world.box_space.vector_table, where='')
    inner = sql[len('COPY (') : sql.rindex(') TO STDOUT')]
    statement, values = client_side(
        inner, {'stream_project': search_world.project, 'stream_states': ['accepted']}
    )
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        plan = '\n'.join(r[0] for r in app_explain(conn, f'EXPLAIN {statement}', values).fetchall())
    table = search_world.box_space.vector_table.split('.', 1)[1]
    assert f'Seq Scan on {table}' not in plan, plan
    lines = plan.splitlines()
    assert any(f'Index Scan using {table}_pkey' in line for line in lines), plan
    # the vector rows come in key order from their primary key; the only sort left is of the narrow
    # box rows (a sort of the 2 KB vector rows is the fault this test guards)
    sorts = [line for line in lines if re.match(r'\s*(->\s+)?Sort\s+\(cost', line)]
    assert all(int(re.findall(r'width=(\d+)', line)[0]) < NARROW_ROW_BYTES for line in sorts), plan
    sort_keys = [line.split('Sort Key:')[1].strip() for line in lines if 'Sort Key:' in line]
    assert all(key.startswith('bs.') for key in sort_keys), plan
