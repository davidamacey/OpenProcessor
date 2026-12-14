"""Plans of the storage-tree link deletes of ``storage_tree_links`` as the application role (needs PostgreSQL 18).

The links of a project are found by ``uq_storage_tree_links_link_path`` (the project and the path); over
30,000 links beside a neighbour's the delete of a few paths reads that index and no sequential scan.
"""

from __future__ import annotations

import pytest
from _site_plan import assert_plan, connect, plan_of, reads_by_index
from _site_world import ITEM_WORLD_TABLES, item_world_seed, world_of
from fixtures.seed_cache import Seed

from src.db.repos import storage_tree_links


pytestmark = pytest.mark.db

PG_SEED = Seed(item_world_seed, defer_foreign_keys=ITEM_WORLD_TABLES)


@pytest.fixture(scope='module')
def world(pg):
    project = world_of(pg, PG_SEED)
    with connect(pg) as conn:
        conn.execute(
            'INSERT INTO storage_tree_links (photo_key, project_id, link_path, template_rev) '
            "SELECT photo_key, project_id, 'tree/' || photo_key || '.jpg', 1 FROM photos"
        )
        conn.execute('ANALYZE storage_tree_links')
        yield conn, project


def test_forgetting_paths_reads_the_unique_path_index(world) -> None:
    conn, project = world
    paths = [f'tree/{n}.jpg' for n in range(1, 30)]
    plan = plan_of(
        conn, storage_tree_links.FORGET_SQL, {'p': project, 'paths': paths}, project=project
    )
    assert 'uq_storage_tree_links_link_path' in plan, plan
    reads_by_index(plan, 'storage_tree_links')
    assert_plan(plan, never_scanned=('storage_tree_links',))
