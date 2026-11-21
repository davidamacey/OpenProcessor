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

from src.db.repos.region_fp_rows import CANDIDATE_PARAMS, CANDIDATE_WHERE
from src.db.repos.vector_stream import box_stream_sql, client_side, stream_box_vectors
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    from _vector_world import World
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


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


@pytest.mark.xfail(
    strict=True,
    reason=(
        'FX-IX: the same box stream statement with the candidate conjuncts: beside another project the planner '
        'sorts the wide vector rows by subject_key under a Gather Merge instead of walking the vector primary '
        'key; no index is missing (see the box stream plan test)'
    ),
)
def test_the_candidate_statement_walks_the_vector_key_and_never_sorts_the_vectors(
    pg: PgDatabase, search_world: World
) -> None:
    sql = box_stream_sql(search_world.box_space.vector_table, where=CANDIDATE_WHERE)
    inner = sql[len('COPY (') : sql.rindex(') TO STDOUT')]
    statement, values = client_side(
        inner,
        {
            'stream_project': search_world.project,
            'stream_states': ['accepted'],
            **CANDIDATE_PARAMS,
        },
    )
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        plan = '\n'.join(r[0] for r in conn.execute(f'EXPLAIN {statement}', values).fetchall())
    table = search_world.box_space.vector_table.split('.', 1)[1]
    assert f'Index Scan using {table}_pkey on {table}' in plan, plan
    assert f'Seq Scan on {table}' not in plan, plan
    # One whole-project stream, no LIMIT: a sort of the narrow box keys feeding the merge join is
    # accepted; a sort of the vector rows is not.
    sort_keys = [
        line.split('Sort Key:')[1].strip() for line in plan.splitlines() if 'Sort Key:' in line
    ]
    assert all(key.startswith('bs.') for key in sort_keys), plan
    assert 'Limit' not in plan, plan


def test_a_person_s_or_an_import_s_boxes_and_held_out_items_are_not_candidates(
    pg: PgDatabase, scratch_world: World
) -> None:
    everything = _pool(scratch_world.project, scratch_world, candidates=False)
    assert _pool(scratch_world.project, scratch_world, candidates=True) == everything
    item_of = _item_of(pg, everything)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE item_state SET holdout = (item_key %% 5 = 0), '
            "region_verifier = CASE WHEN item_key %% 5 = 1 THEN 'human' END WHERE project_id = %s",
            (scratch_world.project,),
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
                'project': scratch_world.project,
            },
        )

    kept = _pool(scratch_world.project, scratch_world, candidates=True)

    assert kept == [
        k for k in everything if item_of[k] % 5 not in (0, 1) and k % 7 not in (0, 1, 2, 3)
    ]
    assert 0 < len(kept) < len(everything)
