"""The false-positive matcher's candidate pool on the record (lane S6a; pending the wave run: needs
PostgreSQL 18).

The pool is the box stream over the accepted boxes with ``CANDIDATE_WHERE``: a held-out item, an item
a person verified, and a box a person made or rejected or typed, or an import wrote and not as a
suggestion, are not rows. The plan test reads the planner's own choice after ``ANALYZE`` (no setting
changed) at 100,000 boxes: the stream walks the vector table by its primary key and sorts only the
narrow ``box_state`` join keys, never the vector rows (the join choice at the gate's size belongs
to lane GS).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest
from _item_read_support import seed_items
from _vector_world import World, _seed_boxes, _space, new_project

from src.db.repos.region_fp_rows import CANDIDATE_PARAMS, CANDIDATE_WHERE
from src.db.repos.vector_stream import box_stream_sql, client_side, stream_box_vectors
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import Target


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_vector_world']
PLAN_ITEMS = 100_000  # the size of the box stream's plan test (``test_region_row_pages``)
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry', 'bound_async_engine')]


def _pool(project: uuid.UUID, world: World, *, candidates: bool) -> list[int]:
    async def run() -> list[int]:
        async with async_session_factory()() as session, project_tx(session, project):
            return [
                key
                async for block in stream_box_vectors(
                    session,
                    project,
                    table=world.box_space.vector_table,
                    dim=world.dim,
                    states=('accepted',),
                    where=CANDIDATE_WHERE if candidates else '',
                    params=CANDIDATE_PARAMS if candidates else None,
                )
                for key in block.keys
            ]

    return asyncio.run(run())


def _item_of(pg: PgDatabase, keys: list[int]) -> dict[int, int]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return dict(
            conn.execute(
                'SELECT box_key, item_key FROM box_state WHERE box_key = ANY(%s)', (keys,)
            ).fetchall()
        )


def test_a_person_s_or_an_import_s_boxes_and_held_out_items_are_not_candidates(
    pg: PgDatabase, search_world: World
) -> None:
    everything = _pool(search_world.project, search_world, candidates=False)
    assert _pool(search_world.project, search_world, candidates=True) == everything
    item_of = _item_of(pg, everything)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE item_state SET holdout = (item_key %% 5 = 0), '
            "region_verifier = CASE WHEN item_key %% 5 = 1 THEN 'human' END WHERE project_id = %s",
            (search_world.project,),
        )
        conn.execute(
            'UPDATE box_state SET '
            'source = CASE box_key %% 7 WHEN 0 THEN %(human)s WHEN 3 THEN %(import)s END, '
            'rejection_reason = CASE WHEN box_key %% 7 = 1 THEN %(reason)s END, '
            'text_source = CASE WHEN box_key %% 7 = 2 THEN %(human)s END '
            'WHERE project_id = %(project)s',
            {
                'human': CANDIDATE_PARAMS['fp_human'],
                'import': CANDIDATE_PARAMS['fp_import'],
                'reason': CANDIDATE_PARAMS['fp_human_reason'],
                'project': search_world.project,
            },
        )

    kept = _pool(search_world.project, search_world, candidates=True)

    assert kept == [
        k for k in everything if item_of[k] % 5 not in (0, 1) and k % 7 not in (0, 1, 2, 3)
    ]
    assert 0 < len(kept) < len(everything)


@pytest.fixture
def plan_world(pg: PgDatabase, pg_registry: object, bound_async_engine: object) -> World:
    """A project of ``PLAN_ITEMS`` items with a box and a box vector each, ``ANALYZE`` run, so the
    planner chooses on the statistics of a real pool (the toy world of the other tests is small enough
    for it to hash-join and sort). Every vector is the same one: the plan does not read its values."""
    project = new_project()
    box_space = _space(project, Target.BOX)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        seed_items(conn, project, PLAN_ITEMS)
        _seed_boxes(conn, project)
        conn.execute(
            f'INSERT INTO {box_space.vector_table} (subject_key, project_id, input_rev, embedding) '
            'SELECT box_key, project_id, 0, '
            f'array_fill(0.1::real, ARRAY[{int(box_space.dim)}])::vector({int(box_space.dim)})::halfvec '
            'FROM box_state WHERE project_id = %s',
            (project,),
        )
        for table in (box_space.vector_table, 'item_state', 'items', 'box_state'):
            conn.execute(f'ANALYZE {table}')
    return World(project, box_space, box_space, box_space.dim)


def test_the_candidate_statement_walks_the_vector_key_and_never_sorts_the_vectors(
    pg: PgDatabase, plan_world: World
) -> None:
    sql = box_stream_sql(plan_world.box_space.vector_table, where=CANDIDATE_WHERE)
    inner = sql[len('COPY (') : sql.rindex(') TO STDOUT')]
    statement, values = client_side(
        inner,
        {
            'stream_project': plan_world.project,
            'stream_states': ['accepted'],
            **CANDIDATE_PARAMS,
        },
    )
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        plan = '\n'.join(r[0] for r in conn.execute(f'EXPLAIN {statement}', values).fetchall())
    table = plan_world.box_space.vector_table.split('.', 1)[1]
    assert f'Index Scan using {table}_pkey on {table}' in plan, plan
    assert f'Seq Scan on {table}' not in plan, plan
    # One whole-project stream, no LIMIT: a sort of the narrow box keys feeding the merge join is
    # accepted; a sort of the vector rows is not.
    sort_keys = [
        line.split('Sort Key:')[1].strip() for line in plan.splitlines() if 'Sort Key:' in line
    ]
    assert all(key.startswith('bs.') for key in sort_keys), plan
    assert 'Limit' not in plan, plan
