"""The vector stream reads a scope's vectors in one binary ``COPY`` (15a 6.4, 15b section 10).

Pass rules: the rows arrive in item-key order with the wire id of each item and the vector stored
(a round trip of the binary ``halfvec``); a filter keeps exactly the rows the filter SQL keeps; a limit
stops the read; under another project's scope nothing arrives (row security); and the statement's
``EXPLAIN`` of the whole-project statement walks the vector table by its primary key with no sort
node (a pool of ten million vectors must not be sorted, 15b section 10); under a selective filter the
planner may drive from the filtered ``item_state`` rows and sort only those. The planner is left as it is, on a project of a hundred thousand items. The
stream rate at a million vectors belongs to the speed benchmark.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import numpy as np
import psycopg
import pytest
from _app_plan import app_explain
from _vector_world import WORLD_TABLES, fill_vectors, search_world_seed, service_env
from fixtures.seed_cache import Seed

from src.db.repos.embedding_spaces import list_spaces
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
from src.domain.embedding_spaces import Role, Target
from src.services.projects.store import run_repo


if TYPE_CHECKING:
    from _vector_world import World
    from fixtures.postgres import PgDatabase

    from src.db.repos.embedding_spaces import SpaceRow

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _seed(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    return search_world_seed(conn)


PG_SEED = Seed(_seed, defer_foreign_keys=WORLD_TABLES)


FILTER = 's.class_id = 1'


def _read(
    project: uuid.UUID, search_world: World, *, where: str = '', limit: int | None = None
) -> list[VectorBlock]:
    async def run() -> list[VectorBlock]:
        async with async_session_factory()() as session, project_tx(session, project):
            return [
                block
                async for block in stream_item_vectors(
                    session,
                    project,
                    table=search_world.item_space.vector_table,
                    dim=search_world.dim,
                    where=where,
                    limit=limit,
                )
            ]

    return asyncio.run(run())


SAMPLE = 500
"""Rows whose vectors a test compares one by one (a hundred thousand vectors do not fit a Python list)."""


def _stored(
    pg: PgDatabase, search_world: World, where: str, limit: int | None = None
) -> list[tuple[Any, ...]]:
    """What the table and ``item_state`` hold for the same scope, read the plain way."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(
            f'SELECT v.subject_key, i.crop_id, CAST(v.embedding AS real[]) '
            f'FROM {search_world.item_space.vector_table} v '
            'JOIN item_state s ON s.item_key = v.subject_key '
            'JOIN items i ON i.item_key = s.item_key '
            f'WHERE s.project_id = %s {"AND " + where if where else ""} ORDER BY v.subject_key '
            'LIMIT %s',
            (search_world.project, limit),
        ).fetchall()


def _subject_keys(pg: PgDatabase, search_world: World, where: str) -> list[int]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return [
            r[0]
            for r in conn.execute(
                f'SELECT v.subject_key FROM {search_world.item_space.vector_table} v '
                'JOIN item_state s ON s.item_key = v.subject_key '
                f'WHERE s.project_id = %s {"AND " + where if where else ""} ORDER BY v.subject_key',
                (search_world.project,),
            )
        ]


def test_the_stream_returns_every_vector_in_key_order_with_the_wire_id(
    pg: PgDatabase, search_world: World
) -> None:
    blocks = _read(search_world.project, search_world, limit=SAMPLE)
    stored = _stored(pg, search_world, '', SAMPLE)
    keys = [k for b in blocks for k in b.keys]
    assert keys == [row[0] for row in stored]
    assert keys == sorted(keys)
    assert [c for b in blocks for c in b.crop_ids] == [row[1] for row in stored]
    matrix = np.concatenate([b.matrix for b in blocks])
    assert matrix.shape == (len(stored), search_world.dim)
    np.testing.assert_array_equal(matrix, np.array([row[2] for row in stored], dtype=np.float32))


def test_a_filter_keeps_the_rows_the_filter_sql_keeps(pg: PgDatabase, search_world: World) -> None:
    blocks = _read(search_world.project, search_world, where=FILTER)
    keys = [k for b in blocks for k in b.keys]
    assert keys == _subject_keys(pg, search_world, FILTER)
    assert 0 < len(keys) < len(_subject_keys(pg, search_world, ''))


def test_a_limit_stops_the_read_after_that_many_rows(search_world: World) -> None:
    blocks = _read(search_world.project, search_world, limit=7)
    assert sum(len(b.keys) for b in blocks) == 7


def test_under_another_projects_scope_nothing_arrives(search_world: World) -> None:
    from _vector_world import new_project

    assert _read(new_project(), search_world) == []


def _item_plan(pg: PgDatabase, search_world: World, where: str) -> str:
    sql = item_stream_sql(search_world.item_space.vector_table, where=where, limit=False)
    inner = sql[len('COPY (') : sql.rindex(') TO STDOUT')]
    statement, values = client_side(inner, {'stream_project': search_world.project})
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return '\n'.join(r[0] for r in app_explain(conn, f'EXPLAIN {statement}', values).fetchall())


def test_the_statement_walks_the_vector_key_and_holds_no_sort(
    pg: PgDatabase, search_world: World
) -> None:
    plan = _item_plan(pg, search_world, '')
    table = search_world.item_space.vector_table.split('.', 1)[1]
    assert f'Index Scan using {table}_pkey on {table}' in plan, plan
    assert f'Seq Scan on {table}' not in plan, plan
    assert 'Sort' not in plan, plan


def test_a_selective_filter_may_drive_from_item_state_but_never_sorts_the_vectors(
    pg: PgDatabase, search_world: World
) -> None:
    """A filter that keeps a fifth of the items makes the filtered ``item_state`` rows the cheap side
    of the join, so the planner sorts that subset by key (its size is the filter's, not the pool's)
    and probes the vector table by its primary key. What must never appear is a sort or a scan of
    the vector table itself: that is what a pool of ten million vectors must not pay."""
    plan = _item_plan(pg, search_world, FILTER)
    table = search_world.item_space.vector_table.split('.', 1)[1]
    assert f'Index Scan using {table}_pkey on {table}' in plan, plan
    assert f'Seq Scan on {table}' not in plan, plan
    sort_keys = [
        line.split('Sort Key:')[1].strip() for line in plan.splitlines() if 'Sort Key:' in line
    ]
    assert all(key == 's.item_key' for key in sort_keys), plan


FRAME_STEP = 3  # every third photo has no frame vector


@pytest.fixture(scope='module')
def frame_space(pg: PgDatabase, search_world: World) -> SpaceRow:
    """The project's own primary frame space (the create made it and its table), with a vector for
    every photo but every third."""

    async def read() -> SpaceRow:
        spaces = await run_repo(
            'read the spaces', list_spaces, search_world.project, target=Target.FRAME
        )
        return next(s for s in spaces if s.role == Role.PRIMARY.value)

    with service_env(pg):
        space = asyncio.run(read())
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        fill_vectors(
            conn,
            space,
            f"(SELECT * FROM photos WHERE project_id = '{search_world.project}' "
            f'AND photo_key % {FRAME_STEP} <> 0)',
            'x.photo_key',
        )
        conn.execute(f'ANALYZE {space.vector_table}')
    return space


def _frames(project: uuid.UUID, key: str, after: int, limit: int) -> FrameBlock:
    async def run() -> FrameBlock:
        async with async_session_factory()() as session, project_tx(session, project):
            return await stream_frame_vectors(session, project, key, after, limit)

    return asyncio.run(run())


def test_the_frame_stream_walks_the_whole_space_in_photo_key_order(
    pg: PgDatabase, search_world: World, frame_space: SpaceRow
) -> None:
    seen: list[int] = []
    after = 0
    batches = 0
    while len(seen) < 10 * 300:
        block = _frames(search_world.project, frame_space.space_key, after, 300)
        assert block.photo_keys
        assert len(block.photo_keys) <= 300
        assert block.matrix.shape == (len(block.photo_keys), search_world.dim)
        seen.extend(block.photo_keys)
        after = block.photo_keys[-1]
        batches += 1
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        stored = [
            r[0]
            for r in conn.execute(
                f'SELECT subject_key FROM {frame_space.vector_table} ORDER BY subject_key LIMIT %s',
                (len(seen),),
            ).fetchall()
        ]
    assert seen == stored
    assert batches > 1


def test_the_frame_stream_reads_the_vectors_that_are_stored(
    pg: PgDatabase, search_world: World, frame_space: SpaceRow
) -> None:
    block = _frames(search_world.project, frame_space.space_key, 0, 10)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        stored = conn.execute(
            f'SELECT CAST(embedding AS real[]) FROM {frame_space.vector_table} '
            'ORDER BY subject_key LIMIT 10'
        ).fetchall()
    np.testing.assert_array_equal(block.matrix, np.array([r[0] for r in stored], dtype=np.float32))


def test_a_project_without_the_frame_space_is_refused(search_world: World) -> None:
    with pytest.raises(VectorStreamError, match='no frame space'):
        _frames(search_world.project, 'no_such_space_v1', 0, 10)


def test_the_frame_stream_walks_the_primary_key_with_no_join_and_no_sort(
    pg: PgDatabase, search_world: World, frame_space: SpaceRow
) -> None:
    statement, values = client_side(
        frame_stream_sql(frame_space.vector_table)[
            len('COPY (') : -len(') TO STDOUT (FORMAT BINARY)')
        ],
        {'stream_project': search_world.project, 'stream_after': 0, 'stream_limit': 300},
    )
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        plan = '\n'.join(r[0] for r in app_explain(conn, f'EXPLAIN {statement}', values).fetchall())
    table = frame_space.vector_table.split('.', 1)[1]
    assert f'Index Scan using {table}_pkey on {table}' in plan, plan
    assert 'Sort' not in plan, plan
    assert 'Join' not in plan, plan
    assert 'item_state' not in plan, plan
