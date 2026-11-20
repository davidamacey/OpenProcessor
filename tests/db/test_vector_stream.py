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

from src.db.repos.embedding_spaces import NewSpace, add_space
from src.db.repos.vector_stream import (
    FrameBlock,
    VectorBlock,
    VectorStreamError,
    client_side,
    frame_stream_sql,
    item_stream_sql,
    stream_frame_vectors,
    stream_item_vectors,
)
from src.db.session import async_session_factory, project_tx
from src.db.vector_names import lock_key_of
from src.domain.embedding_spaces import Role, Status, Target, VectorIndexSpec
from src.services.embedding_spaces.ddl import create_space_tables


if TYPE_CHECKING:
    from _vector_world import World
    from fixtures.postgres import PgDatabase

    from src.db.repos.embedding_spaces import SpaceRow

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


FRAME_KEY = 'frame_stream_v1'
FRAME_STEP = 3  # every third photo has no frame vector


@pytest.fixture
def frame_space(pg: PgDatabase, world: World) -> SpaceRow:
    """A frame space with a vector for every photo but every third; the table is made for real."""

    async def add() -> SpaceRow:
        async with async_session_factory()() as session, project_tx(session, world.project):
            space = await add_space(
                session,
                NewSpace(
                    project_id=world.project,
                    space_key=FRAME_KEY,
                    model_version_id=world.item_space.model_version_id,
                    target=Target.FRAME,
                    dim=world.dim,
                    role=Role.PRIMARY,
                    status=Status.READY,
                    vector_index=VectorIndexSpec(),
                    created_by='test',
                ),
            )
        await create_space_tables(lock_key_of(space.vector_table), [space])
        return space

    space = asyncio.run(add())
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            f'INSERT INTO {space.vector_table} (subject_key, project_id, input_rev, embedding) '
            f'SELECT photo_key, project_id, 0, CAST(CAST(array(SELECT random()::real '
            f'FROM generate_series(1, {int(space.dim)}) WHERE p.project_id IS NOT NULL) '
            f'AS vector({int(space.dim)})) AS halfvec({int(space.dim)})) '
            'FROM photos p WHERE project_id = %s AND photo_key %% %s <> 0',
            (world.project, FRAME_STEP),
        )
        conn.execute(f'ANALYZE {space.vector_table}')
    return space


def _frames(project: uuid.UUID, after: int, limit: int) -> FrameBlock:
    async def run() -> FrameBlock:
        async with async_session_factory()() as session, project_tx(session, project):
            return await stream_frame_vectors(session, project, FRAME_KEY, after, limit)

    return asyncio.run(run())


def test_the_frame_stream_walks_the_whole_space_in_photo_key_order(
    pg: PgDatabase, world: World, frame_space: SpaceRow
) -> None:
    seen: list[int] = []
    after = 0
    batches = 0
    while block := _frames(world.project, after, 300):
        assert len(block.photo_keys) <= 300
        assert block.matrix.shape == (len(block.photo_keys), world.dim)
        seen.extend(block.photo_keys)
        after = block.photo_keys[-1]
        batches += 1
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        stored = [
            r[0]
            for r in conn.execute(
                f'SELECT subject_key FROM {frame_space.vector_table} ORDER BY subject_key'
            ).fetchall()
        ]
    assert seen == stored
    assert batches > 1


def test_the_frame_stream_reads_the_vectors_that_are_stored(
    pg: PgDatabase, world: World, frame_space: SpaceRow
) -> None:
    block = _frames(world.project, 0, 10)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        stored = conn.execute(
            f'SELECT CAST(embedding AS real[]) FROM {frame_space.vector_table} '
            'ORDER BY subject_key LIMIT 10'
        ).fetchall()
    np.testing.assert_array_equal(block.matrix, np.array([r[0] for r in stored], dtype=np.float32))


def test_a_project_without_the_frame_space_is_refused(world: World) -> None:
    with pytest.raises(VectorStreamError, match='no frame space'):
        _frames(world.project, 0, 10)


def test_the_frame_stream_walks_the_primary_key_with_no_join_and_no_sort(
    pg: PgDatabase, world: World, frame_space: SpaceRow
) -> None:
    statement, values = client_side(
        frame_stream_sql(frame_space.vector_table)[
            len('COPY (') : -len(') TO STDOUT (FORMAT BINARY)')
        ],
        {'stream_project': world.project, 'stream_after': 0, 'stream_limit': 300},
    )
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        plan = '\n'.join(r[0] for r in conn.execute(f'EXPLAIN {statement}', values).fetchall())
    table = frame_space.vector_table.split('.', 1)[1]
    assert f'Index Scan using {table}_pkey on {table}' in plan, plan
    assert 'Sort' not in plan, plan
    assert 'Join' not in plan, plan
    assert 'item_state' not in plan, plan
