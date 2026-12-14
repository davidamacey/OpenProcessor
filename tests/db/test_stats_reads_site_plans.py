"""Plans of the dashboard counts as the application role (needs PostgreSQL 18).

Unfiltered, each statement is a grouped read of a ``_now`` summary view by the project key and reads no
item table. Filtered, the same shapes are grouped over the items the filter selects: a whole-project aggregate
by definition, so the plans are run and read for the one thing they must not do, read the project's items
without the project key.
"""

from __future__ import annotations

import pytest
from _site_plan import assert_plan, connect, plan_of, run_real
from _site_world import ITEM_WORLD_TABLES, item_world_seed, world_of
from fixtures.seed_cache import Seed

from src.db.queries.item_filter import FilterSql
from src.db.repos import stats_reads


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = Seed(item_world_seed, defer_foreign_keys=ITEM_WORLD_TABLES)


@pytest.fixture(scope='module')
def world(pg):
    project = world_of(pg, PG_SEED)
    with connect(pg) as conn:
        conn.execute('VACUUM ANALYZE sum_region')
        conn.execute('VACUUM ANALYZE sum_box')
        yield conn, project


@pytest.mark.parametrize(
    'statement', [stats_reads.ITEMS_SQL, stats_reads.REGION_SQL, stats_reads.BOX_SQL]
)
def test_an_unfiltered_count_reads_a_summary_not_the_items(world, statement) -> None:
    conn, project = world
    plan = plan_of(conn, statement, {'project': project}, project=project)
    assert_plan(
        plan,
        never_scanned=(
            'item_state',
            'items',
            'box_state',
            'item_region_results',
        ),
    )


def test_the_unfiltered_rows_run_the_three_statements(world) -> None:
    conn, project = world
    (items, regions, boxes), plans = run_real(
        conn, project, lambda s: stats_reads.unfiltered_rows(s, project)
    )
    assert items
    assert regions is not None
    assert boxes is not None
    assert len(plans) == 3


def test_the_filtered_rows_read_the_project_by_its_key(world) -> None:
    conn, project = world
    (items, regions, boxes), plans = run_real(
        conn,
        project,
        lambda s: stats_reads.filtered_rows(s, project, FilterSql('NOT s.holdout', {})),
    )
    assert items
    assert regions
    assert boxes
    assert len(plans) == 3
    for plan in plans:
        assert 'project_id' in plan, plan
