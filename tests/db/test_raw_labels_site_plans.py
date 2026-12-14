"""Plan of the unmatched-answer total as the application role (needs PostgreSQL 18).

``unmatched_total`` sums one class source of the project's item summary (``sum_items_now``: the base rows plus
the open deltas). It reads the summary by the project's key, never the items.
"""

from __future__ import annotations

import pytest
from _item_read_support import fill_item_summary, new_project, seed_items
from _site_plan import connect, run

from src.db.repos.raw_labels import unmatched_total


pytestmark = pytest.mark.db

ITEMS = 20_000


@pytest.fixture(scope='module')
def world(pg):
    with connect(pg) as conn:
        mine, other = new_project(conn), new_project(conn)
        for project in (mine, other):
            seed_items(conn, project, ITEMS)
            fill_item_summary(conn, project)
        conn.execute('VACUUM ANALYZE sum_items')
        conn.execute('ANALYZE items')
        conn.execute('ANALYZE item_state')
        yield conn, mine


def test_the_total_reads_the_summary_not_the_items(world) -> None:
    conn, project = world
    found, plans = run(conn, project, lambda s: unmatched_total(s, project))
    assert found == 0
    [plan] = plans
    assert 'sum_items' in plan, plan
    for table in ('items', 'item_state', 'photos'):
        assert f'Seq Scan on {table}' not in plan, plan
