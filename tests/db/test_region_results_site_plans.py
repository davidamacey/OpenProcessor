"""Plan of the region-status read of ``region_results`` as the application role (needs PostgreSQL 18).

``current_statuses`` reads a batch of items' stored region status by the item key (the primary key of
``item_region_results``), never the table in full.
"""

from __future__ import annotations

import pytest
from _site_plan import connect, run_real
from _site_world import ITEM_WORLD_TABLES, item_world_seed, world_of
from fixtures.seed_cache import Seed

from src.db.repos import region_results


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = Seed(item_world_seed, defer_foreign_keys=ITEM_WORLD_TABLES)


def test_the_statuses_of_a_batch_are_read_by_the_item_key(pg) -> None:
    project = world_of(pg, PG_SEED)
    with connect(pg) as conn:
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key '
                'OFFSET 2000 LIMIT 100',
                (project,),
            )
        ]
        found, plans = run_real(conn, project, lambda s: region_results.current_statuses(s, keys))
    assert set(found) == set(keys)
    assert all(status is not None for status in found.values())
    assert 'Seq Scan' not in plans[0], plans[0]
    assert 'item_region_results' in plans[0], plans[0]
