"""Plans of the region false-positive matcher's row reads as the application role (needs PostgreSQL 18).

A page of box keys or item keys is read by key: ``box_state`` by ``ix_box_state_box_key``, the item's boxes by the
item key, with the machine row and the region result joined by their keys. At 30,000 items beside a neighbour's
no statement reads a table in full.
"""

from __future__ import annotations

import pytest
from _site_plan import connect, run_real
from _site_world import ITEM_WORLD_TABLES, item_world_seed, world_of
from fixtures.seed_cache import Seed

from src.db.repos import region_fp_rows


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = Seed(item_world_seed, defer_foreign_keys=ITEM_WORLD_TABLES)
PAGE = 50


@pytest.fixture(scope='module')
def world(pg):
    project = world_of(pg, PG_SEED)
    with connect(pg) as conn:
        items = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key '
                'OFFSET 1000 LIMIT %s',
                (project, PAGE),
            )
        ]
        boxes = [
            r[0]
            for r in conn.execute(
                'SELECT box_key FROM box_state WHERE item_key = ANY(%s)', (items,)
            )
        ]
        yield conn, project, items, boxes


def _no_scan(plans: list[str]) -> None:
    for plan in plans:
        for table in ('box_state', 'region_boxes', 'item_region_results', 'item_state'):
            assert f'Seq Scan on {table}' not in plan, plan


def test_the_items_of_boxes_are_read_by_the_box_key_index(world) -> None:
    conn, project, items, boxes = world
    found, plans = run_real(conn, project, lambda s: region_fp_rows.item_keys_of_boxes(s, boxes))
    assert found == items
    assert 'ix_box_state_box_key' in plans[0], plans[0]
    _no_scan(plans)


def test_the_boxes_of_items_are_read_by_item_with_their_rows_joined_by_key(world) -> None:
    conn, project, items, _ = world
    found, plans = run_real(conn, project, lambda s: region_fp_rows.item_box_rows(s, items))
    assert {r.item_key for r in found} == set(items)
    _no_scan(plans)
