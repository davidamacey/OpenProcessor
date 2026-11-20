"""The vector stream reads a scope's vectors in one binary ``COPY`` (15a 6.4, 15b section 10).

Pass rules: the rows arrive in item-key order with the wire id of each item and the vector stored
(a round trip of the binary ``halfvec``); a filter keeps exactly the rows the filter SQL keeps; a limit
stops the read; under another project's scope nothing arrives (row security); and the statement's
``EXPLAIN`` walks the vector table by its primary key and probes ``item_state`` and ``items`` by
key, with no sort node: a pool of ten million vectors must not be sorted (15b section 10). The
planner is set as ``test_vector_search.py`` sets it, so a plan that could use an index must. The
stream rate at a million vectors belongs to the speed benchmark.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import numpy as np
import psycopg
import pytest

from src.db.repos.vector_stream import (
    VectorBlock,
    client_side,
    item_stream_sql,
    stream_item_vectors,
)
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    from _vector_world import World
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry', 'bound_async_engine')]

FILTER = 's.class_id = 1'


def _read(
    project: uuid.UUID, world: World, *, where: str = '', limit: int | None = None
) -> list[VectorBlock]:
    async def run() -> list[VectorBlock]:
        async with async_session_factory()() as session, project_tx(session, project):
            return [
                block
                async for block in stream_item_vectors(
                    session,
                    project,
                    table=world.item_space.vector_table,
                    dim=world.dim,
                    where=where,
                    limit=limit,
                )
            ]

    return asyncio.run(run())


def _stored(pg: PgDatabase, world: World, where: str) -> list[tuple[Any, ...]]:
    """What the table and ``item_state`` hold for the same scope, read the plain way."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(
            f'SELECT v.subject_key, i.crop_id, CAST(v.embedding AS real[]) '
            f'FROM {world.item_space.vector_table} v '
            'JOIN item_state s ON s.item_key = v.subject_key '
            'JOIN items i ON i.item_key = s.item_key '
            f'WHERE s.project_id = %s {"AND " + where if where else ""} ORDER BY v.subject_key',
            (world.project,),
        ).fetchall()


def test_the_stream_returns_every_vector_in_key_order_with_the_wire_id(
    pg: PgDatabase, world: World
) -> None:
    blocks = _read(world.project, world)
    stored = _stored(pg, world, '')
    keys = [k for b in blocks for k in b.keys]
    assert keys == [row[0] for row in stored]
    assert keys == sorted(keys)
    assert [c for b in blocks for c in b.crop_ids] == [row[1] for row in stored]
    matrix = np.concatenate([b.matrix for b in blocks])
    assert matrix.shape == (len(stored), world.dim)
    np.testing.assert_array_equal(matrix, np.array([row[2] for row in stored], dtype=np.float32))


def test_a_filter_keeps_the_rows_the_filter_sql_keeps(pg: PgDatabase, world: World) -> None:
    blocks = _read(world.project, world, where=FILTER)
    keys = [k for b in blocks for k in b.keys]
    assert keys == [row[0] for row in _stored(pg, world, FILTER)]
    assert 0 < len(keys) < len(_stored(pg, world, ''))


def test_a_limit_stops_the_read_after_that_many_rows(world: World) -> None:
    blocks = _read(world.project, world, limit=7)
    assert sum(len(b.keys) for b in blocks) == 7


def test_under_another_projects_scope_nothing_arrives(world: World) -> None:
    from _vector_world import new_project

    assert _read(new_project(), world) == []


def test_the_statement_walks_the_vector_key_and_holds_no_sort(pg: PgDatabase, world: World) -> None:
    sql = item_stream_sql(world.item_space.vector_table, where=FILTER, limit=False)
    inner = sql[len('COPY (') : sql.rindex(') TO STDOUT')]
    statement, values = client_side(inner, {'stream_project': world.project})
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('SET enable_seqscan = off')
        plan = '\n'.join(r[0] for r in conn.execute(f'EXPLAIN {statement}', values).fetchall())
    table = world.item_space.vector_table.split('.', 1)[1]
    assert f'Index Scan using {table}_pkey on {table}' in plan, plan
    assert f'Seq Scan on {table}' not in plan, plan
    assert 'Sort' not in plan, plan
