"""The dashboard's embedding breakdown reads the primary item space's vector table and its gaps (S3).

On the project of ``_vector_world`` (2000 items, a vector for all but every fifth): the counts match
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
from _vector_world import ROWS, World, _plan_run, new_project
from sqlalchemy import text

from src.db.queries.item_filter import FilterScope, item_filter_sql
from src.db.repos import vector_state_counts
from src.db.session import async_session_factory, project_tx
from src.domain.item_filter import ItemFilter


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase


pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry', 'bound_async_engine')]

MISSING = ROWS // 5  # every fifth item has no vector


def _gaps(pg: PgDatabase, world: World) -> None:
    """Of the items without a vector: 100 are 'not_selected', 50 'failed'; plus a stale gap on an item
    that has a vector (a later vector makes the gap stale, so it must count as embedded)."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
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
    pg: PgDatabase, search_world: World
) -> None:
    _gaps(pg, search_world)
    counts, _ = _count(pg, search_world)
    assert counts == (ROWS - MISSING, 100, MISSING - 150, 50)
    assert sum(counts) == ROWS


def test_the_counts_equal_the_rows_of_the_embedding_state_filter(
    pg: PgDatabase, search_world: World
) -> None:
    _gaps(pg, search_world)
    counts, _ = _count(pg, search_world)
    scope = FilterScope(
        item_vector_table=search_world.item_space.vector_table,
        item_space_id=search_world.item_space.id,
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
                {**sql.params, 'flt_project': search_world.project},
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


def test_the_statement_probes_both_tables_by_their_primary_keys(
    pg: PgDatabase, search_world: World
) -> None:
    _gaps(pg, search_world)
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
