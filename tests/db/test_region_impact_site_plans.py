"""Plans of the region-profile impact reads as the application role (needs PostgreSQL 18).

The grouped read joins the project's region results to their analysers and item state by the project key; the
validated count reads the region summary by its key. The neighbour's rows sit in the same tables.
"""

from __future__ import annotations

import pytest
from _site_plan import assert_plan, connect, plan_of
from _site_world import ITEM_WORLD_TABLES, item_world_seed, world_of
from fixtures.seed_cache import Seed

from src.db.repos import region_impact


pytestmark = pytest.mark.db

PG_SEED = Seed(item_world_seed, defer_foreign_keys=ITEM_WORLD_TABLES)


@pytest.fixture(scope='module')
def world(pg):
    project = world_of(pg, PG_SEED)
    with connect(pg) as conn:
        yield conn, project


def test_the_groups_read_the_project_by_its_key(world) -> None:
    conn, project = world
    plan = plan_of(conn, region_impact.GROUPS_SQL, {'project': project}, project=project)
    assert 'item_region_results' in plan, plan
    assert 'Index' in plan.split('item_region_results')[1].splitlines()[0] or 'Bitmap' in plan, plan
    assert_plan(plan, never_scanned=('item_region_results',))


def test_the_validated_count_reads_the_summary_not_the_items(world) -> None:
    conn, project = world
    plan = plan_of(conn, region_impact.VALIDATED_SQL, {'project': project}, project=project)
    assert 'sum_region' in plan, plan
    assert_plan(
        plan,
        never_scanned=(
            'item_state',
            'items',
        ),
    )
