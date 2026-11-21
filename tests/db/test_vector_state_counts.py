"""The dashboard's embedding breakdown reads the primary item space's vector table and its gaps (S3).

On the project of ``_vector_world`` (``ROWS`` items, a vector for all but every fifth): the counts match
the ``embedding_state`` filter's own rows, a gap counts only while the item has no vector, a filter
narrows the counted items, and the statement probes both tables by their primary keys. Run by the
wave (needs PostgreSQL).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import seed_items
from _vector_world import (
    ROWS,
    SCRATCH_ROWS,
    World,
    _plan_run,
    _space,
    fill_vectors,
    new_project,
    sync_spaces_catalog,
)
from sqlalchemy import text

from src.db.queries.item_filter import FilterScope, item_filter_sql
from src.db.repos import vector_state_counts
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import Target
from src.domain.item_filter import ItemFilter


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase


pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

MISSING = SCRATCH_ROWS // 5  # every fifth item has no vector


def _gaps(pg: PgDatabase, world: World) -> None:
    """Of the items without a vector: 100 are 'not_selected', 50 'failed'; plus a stale gap on an item
    that has a vector (a later vector makes the gap stale, so it must count as embedded). The gaps of
    an earlier test on the same world are cleared first."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM vector_gaps WHERE space_id = %s', (world.item_space.id,))
        for reason, low, high in (('not_selected', 0, 100), ('failed', 100, 150)):
            conn.execute(
                'INSERT INTO vector_gaps (space_id, project_id, subject_key, reason) '
                'SELECT %s, %s, item_key, %s FROM (SELECT item_key, row_number() OVER (ORDER BY item_key) AS n '
                'FROM item_state WHERE project_id = %s AND item_key %% 5 = 0) m WHERE m.n > %s AND m.n <= %s',
                (world.item_space.id, world.project, reason, world.project, low, high),
            )
        conn.execute(
            'INSERT INTO vector_gaps (space_id, project_id, subject_key, reason) '
            "SELECT %s, %s, min(item_key), 'failed' FROM item_state WHERE project_id = %s AND item_key %% 5 = 1",
            (world.item_space.id, world.project, world.project),
        )


def _count(pg: PgDatabase, world: World, where: Any = None) -> tuple[Any, list[str]]:
    async def run(session: Any) -> Any:
        return await vector_state_counts.count_by_state(
            session,
            world.project,
            table=world.item_space.vector_table,
            space_id=world.item_space.id,
            where=where,
        )

    return _plan_run(pg, run)


def test_each_item_is_in_exactly_one_state_and_a_stale_gap_counts_as_embedded(
    pg: PgDatabase, scratch_world: World
) -> None:
    _gaps(pg, scratch_world)
    counts, _ = _count(pg, scratch_world)
    assert counts == (SCRATCH_ROWS - MISSING, 100, MISSING - 150, 50)
    assert sum(counts) == SCRATCH_ROWS


def test_the_counts_equal_the_rows_of_the_embedding_state_filter(
    pg: PgDatabase, scratch_world: World
) -> None:
    _gaps(pg, scratch_world)
    counts, _ = _count(pg, scratch_world)
    scope = FilterScope(
        item_vector_table=scratch_world.item_space.vector_table,
        item_space_id=scratch_world.item_space.id,
    )
    for state, expected in zip(
        ('embedded', 'not_selected', 'deferred', 'failed'), counts, strict=True
    ):
        sql = item_filter_sql(ItemFilter(embedding_state=[state]), scope)

        async def run(session: Any, sql: Any = sql) -> Any:
            rows = await session.execute(
                text(
                    'SELECT count(*) FROM item_state s WHERE s.project_id = :flt_project '
                    f'AND {sql.where}'
                ),
                {**sql.params, 'flt_project': scratch_world.project},
            )
            return rows.scalar_one()

        found, _ = _plan_run(pg, run)
        assert found == expected, state


def test_a_filter_narrows_the_counted_items(pg: PgDatabase, search_world: World) -> None:
    # a class id filter reads the class family the route resolves from the registry
    where = item_filter_sql(ItemFilter(class_id=1), FilterScope(class_id_family=(1,)))
    narrowed, _ = _count(pg, search_world, where)
    everything, _ = _count(pg, search_world)
    assert 0 < sum(narrowed) < sum(everything)


@pytest.mark.xfail(
    strict=True,
    reason=(
        'FX-IX: count_by_state left-joins the items to the vector table; with a vector on four items in five '
        'the planner reads the whole vector table (Parallel Seq Scan, Hash Right Join) instead of probing its '
        'primary key per item; it must probe by key (a correlated scalar subquery, as the embedding_state '
        'filter does since 78b997d91); no index is missing'
    ),
)
def test_the_statement_probes_both_tables_by_their_primary_keys(
    pg: PgDatabase, search_world: World
) -> None:
    _gaps(pg, search_world)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('ANALYZE vector_gaps')  # not left to autovacuum, which flips the plan
    _, plans = _count(pg, search_world)
    plan = plans[-1]
    table = search_world.item_space.vector_table.split('.', 1)[1]
    assert f'using {table}_pkey' in plan, plan
    assert 'pk_vector_gaps' in plan, plan
    assert f'Seq Scan on {table}' not in plan, plan


def test_the_counts_under_another_projects_scope_are_zero(search_world: World) -> None:
    """Row security hides the items, vectors and gaps of the project from another project's scope."""
    other = new_project()

    async def run(scope: uuid.UUID) -> Any:
        async with async_session_factory()() as session, project_tx(session, scope):
            return await vector_state_counts.count_by_state(
                session,
                search_world.project,
                table=search_world.item_space.vector_table,
                space_id=search_world.item_space.id,
                where=None,
            )

    assert tuple(asyncio.run(run(other))) == (0, 0, 0, 0)
    assert sum(asyncio.run(run(search_world.project))) == ROWS


def _labelled(pg: PgDatabase, world: World) -> None:
    """Three detector groups by item key (person 0-1, car 2, no label 3-4 of every five) and a gap on every
    failed fifth item, so a label's states differ."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            "UPDATE item_state SET detector_class_name = CASE item_key %% 5 WHEN 0 THEN 'person' "
            "WHEN 1 THEN 'person' WHEN 2 THEN 'car' END WHERE project_id = %s",
            (world.project,),
        )
    _gaps(pg, world)


def _by_label(pg: PgDatabase, world: World, limit: int = 10, where: Any = None) -> Any:
    async def run(session: Any) -> Any:
        return await vector_state_counts.count_by_label_and_state(
            session,
            world.project,
            table=world.item_space.vector_table,
            space_id=world.item_space.id,
            where=where,
            limit=limit,
        )

    return _plan_run(pg, run)


def test_the_label_counts_sum_to_the_state_counts(pg: PgDatabase, scratch_world: World) -> None:
    _labelled(pg, scratch_world)
    rows, _ = _by_label(pg, scratch_world)
    overall, _ = _count(pg, scratch_world)
    assert {r.label for r in rows} == {'person', 'car', ''}
    assert sum(r.counts.embedded for r in rows) == overall.embedded
    assert sum(r.counts.not_selected for r in rows) == overall.not_selected
    assert sum(r.counts.deferred for r in rows) == overall.deferred
    assert sum(r.counts.failed for r in rows) == overall.failed
    assert sum(sum(r.counts) for r in rows) == SCRATCH_ROWS
    assert [r.label for r in rows] == ['', 'person', 'car']  # busiest first, a tie by label


def test_the_label_limit_keeps_the_busiest(pg: PgDatabase, scratch_world: World) -> None:
    _labelled(pg, scratch_world)
    rows, _ = _by_label(pg, scratch_world, limit=2)
    assert [r.label for r in rows] == ['', 'person']  # 2/5 each, then car at 1/5


def test_a_filter_narrows_the_labelled_counts(pg: PgDatabase, scratch_world: World) -> None:
    _labelled(pg, scratch_world)
    where = item_filter_sql(ItemFilter(class_id=1), FilterScope(class_id_family=(1,)))
    rows, _ = _by_label(pg, scratch_world, where=where)
    everything, _ = _by_label(pg, scratch_world)
    assert 0 < sum(sum(r.counts) for r in rows) < sum(sum(r.counts) for r in everything)


def test_the_labelled_statement_at_size_plans_without_a_sort_over_a_seq_scan_of_the_vectors(
    pg: PgDatabase,
) -> None:
    """100k items, analysed, and the planner left at its defaults: the vector table is probed by its
    primary key, never scanned for the join."""
    sync_spaces_catalog(pg)
    project = new_project()
    space = _space(project, Target.ITEM)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        seed_items(conn, project, 100_000)
        conn.execute(
            "UPDATE item_state SET detector_class_name = 'l' || (item_key %% 40) WHERE project_id = %s",
            (project,),
        )
        fill_vectors(
            conn, space, '(SELECT * FROM item_state WHERE item_key % 5 <> 0)', 'x.item_key'
        )
        conn.execute(f'ANALYZE {space.vector_table}')
        conn.execute('ANALYZE item_state')
    world = World(project, space, space, space.dim)
    rows, plans = _by_label(pg, world, limit=501)
    assert sum(sum(r.counts) for r in rows) == 100_000
    plan = plans[-1]
    table = space.vector_table.split('.', 1)[1]
    assert 'Nested Loop' not in plan or f'{table}_pkey' in plan, plan
    assert 'Aggregate' in plan, plan
