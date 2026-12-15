"""The cluster refresh's pool count and the search coverage count read no vector heap (pending the wave run:
needs PostgreSQL 18).

``count_filtered`` answers "how many subjects pass the filter and have a vector": every two minutes per
project in the cluster refresh and once per photo search. A vector table holds the vector inline, so a hash
join of the filtered subjects against it is a sequential scan of the whole table (200 MB for a project of
76,000 items: 25,343 pages for one number). The project here is created AFTER another with the same kind of
rows (``_vector_world.late_world``), so a scan or a key walk that reads another project's rows shows. Pass
rule: the statement holds no ``Seq Scan`` of the vector table and probes its primary key by an index-only
scan; the number equals a count written by hand over the same rows. The planner keeps its defaults.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _site_plan import run_pg
from _vector_world import WORLD_TABLES, World, _bare, late_world_seed
from fixtures.seed_cache import Seed

from src.db.queries.cluster_pool import residual_pool_where
from src.db.repos import vector_search
from src.domain.embedding_spaces import Target
from src.domain.ingest_class_sources import confident_class_sources
from src.services.periodic.cluster_refresh import POOL_COUNT_CAP


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase


pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _seed(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    return late_world_seed(conn)


PG_SEED = Seed(_seed, defer_foreign_keys=WORLD_TABLES)


def _count(pg: PgDatabase, world: World) -> tuple[int, list[str]]:
    pool = residual_pool_where(exclude_holdout=False)

    async def run(session: Any) -> int:
        return await vector_search.count_filtered(
            session,
            world.project,
            target=Target.ITEM,
            table=world.item_space.vector_table,
            where=pool.where,
            params=pool.params,
            cap=POOL_COUNT_CAP,
        )

    found, plans = run_pg(pg, run)
    return found, plans


def test_the_pool_count_probes_the_vector_key_index_only_and_never_scans_the_vector_table(
    pg: PgDatabase, late_world: World
) -> None:
    found, plans = _count(pg, late_world)
    plan = plans[-1]
    bare = _bare(late_world.item_space.vector_table)
    assert f'Seq Scan on {bare}' not in plan, plan
    assert 'Index Only Scan' in plan, plan
    assert f'on {bare}' in plan, plan
    confident = sorted(confident_class_sources())
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        expected = conn.execute(
            'SELECT count(*) FROM item_state s WHERE s.project_id = %s AND NOT s.class_validated '
            'AND NOT s.excluded AND (s.class_source IS NULL OR s.class_source <> ALL(%s)) '
            f'AND EXISTS (SELECT 1 FROM {late_world.item_space.vector_table} v WHERE v.subject_key = s.item_key)',
            (late_world.project, confident),
        ).fetchone()
    assert expected is not None
    assert found == expected[0]
    assert found > 0
