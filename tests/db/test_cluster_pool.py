"""The residual pool as the vector stream reads it: who is in, who is out (lane S6b, ruling 5).

Pass rules: an item is in the pool unless it is validated, set aside, or carries a confident
``class_source``; an item with no ``class_source`` is in; a dismissed item is in (the old pool
kept it); the holdout is out only when the caller asks. The rows are compared with the same
predicate written by hand over ``item_state``.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest

from src.db.queries.cluster_pool import residual_pool_where
from src.db.repos.vector_stream import stream_item_vectors
from src.db.session import async_session_factory, project_tx
from src.domain.ingest_class_sources import confident_class_sources


if TYPE_CHECKING:
    from _vector_world import World
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _pool(world: World, *, exclude_holdout: bool) -> list[int]:
    pool = residual_pool_where(exclude_holdout=exclude_holdout)

    async def run() -> list[int]:
        async with async_session_factory()() as session, project_tx(session, world.project):
            return [
                key
                async for block in stream_item_vectors(
                    session,
                    world.project,
                    table=world.item_space.vector_table,
                    dim=world.dim,
                    where=pool.where,
                    params=pool.params,
                )
                for key in block.keys
            ]

    return asyncio.run(run())


def _mark(pg: PgDatabase, world: World, sql: str, *args: object) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(sql, (*args, world.project))


def _keys(pg: PgDatabase, world: World, where: str) -> list[int]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return [
            r[0]
            for r in conn.execute(
                f'SELECT s.item_key FROM {world.item_space.vector_table} v '
                'JOIN item_state s ON s.item_key = v.subject_key '
                f'WHERE s.project_id = %s AND ({where}) ORDER BY 1',
                (world.project,),
            ).fetchall()
        ]


def test_the_pool_is_what_nobody_has_settled(pg: PgDatabase, scratch_world: World) -> None:
    confident = sorted(confident_class_sources())
    assert confident
    _mark(
        pg,
        scratch_world,
        'UPDATE item_state SET class_source = %s WHERE item_key %% 4 = 1 AND project_id = %s',
        confident[0],
    )
    _mark(
        pg,
        scratch_world,
        "UPDATE item_state SET class_source = 'detector' WHERE item_key %% 4 = 2 AND project_id = %s",
    )
    _mark(
        pg,
        scratch_world,
        'UPDATE item_state SET excluded = true WHERE item_key %% 11 = 0 AND project_id = %s',
    )
    expected = _keys(
        pg,
        scratch_world,
        'NOT s.class_validated AND NOT s.excluded AND (s.class_source IS NULL OR s.class_source <> ALL(ARRAY['
        + ','.join(f"'{c}'" for c in confident)
        + ']))',
    )
    got = _pool(scratch_world, exclude_holdout=False)
    assert got == expected
    assert got


def test_a_dismissed_item_stays_in_the_pool(pg: PgDatabase, scratch_world: World) -> None:
    before = set(_pool(scratch_world, exclude_holdout=False))
    victims = sorted(before)[:20]
    assert victims
    _mark(
        pg,
        scratch_world,
        'UPDATE item_state SET review_dismissed_at = now() WHERE item_key = ANY(%s) AND project_id = %s',
        victims,
    )
    assert set(_pool(scratch_world, exclude_holdout=False)) == before


def test_an_item_without_a_class_source_is_in_the_pool(
    pg: PgDatabase, scratch_world: World
) -> None:
    _mark(pg, scratch_world, 'UPDATE item_state SET class_source = NULL WHERE project_id = %s')
    assert _pool(scratch_world, exclude_holdout=False) == _keys(
        pg, scratch_world, 'NOT s.class_validated AND NOT s.excluded'
    )


def test_the_holdout_is_out_only_when_asked(pg: PgDatabase, scratch_world: World) -> None:
    with_holdout = set(_pool(scratch_world, exclude_holdout=False))
    held = sorted(with_holdout)[:10]
    _mark(
        pg,
        scratch_world,
        'UPDATE item_state SET holdout = true WHERE item_key = ANY(%s) AND project_id = %s',
        held,
    )
    assert set(_pool(scratch_world, exclude_holdout=False)) == with_holdout
    assert set(_pool(scratch_world, exclude_holdout=True)) == with_holdout - set(held)


def test_another_projects_pool_is_empty(scratch_world: World) -> None:
    from _vector_world import new_project

    other = new_project()
    pool = residual_pool_where(exclude_holdout=False)

    async def run() -> int:
        async with async_session_factory()() as session, project_tx(session, other):
            return len(
                [
                    b
                    async for b in stream_item_vectors(
                        session,
                        other,
                        table=scratch_world.item_space.vector_table,
                        dim=scratch_world.dim,
                        where=pool.where,
                        params=pool.params,
                    )
                ]
            )

    assert asyncio.run(run()) == 0
    assert isinstance(other, uuid.UUID)
