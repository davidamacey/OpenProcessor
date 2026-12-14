"""Plan of the unchanged-boxes check of the text re-read as the application role (needs PostgreSQL 18).

The check joins the boxes the worker read, as unnested arrays, to ``box_state`` by ``(item_key, box_id)``.
It must probe the table by that key, never read it in full.
"""

from __future__ import annotations

import pytest
from _site_plan import assert_plan, connect, plan_of
from _site_world import ITEM_WORLD_TABLES, item_world_seed, world_of
from fixtures.seed_cache import Seed

from src.db.repos import region_text_reread as reread


pytestmark = pytest.mark.db

PG_SEED = Seed(item_world_seed, defer_foreign_keys=ITEM_WORLD_TABLES)


def test_the_unchanged_check_probes_box_state_by_item_and_box_id(pg) -> None:
    project = world_of(pg, PG_SEED)
    with connect(pg) as conn:
        rows = conn.execute(
            'SELECT item_key, box_id, box_key, bbox FROM box_state WHERE project_id = %s '
            'ORDER BY item_key OFFSET 3000 LIMIT 100',
            (project,),
        ).fetchall()
        params = {
            'items': [r[0] for r in rows],
            'ids': [r[1] for r in rows],
            'keys': [r[2] for r in rows],
            'x1': [r[3][0] for r in rows],
            'y1': [r[3][1] for r in rows],
            'x2': [r[3][2] for r in rows],
            'y2': [r[3][3] for r in rows],
            'typed': ['human'],
        }
        plan = plan_of(conn, reread.UNCHANGED_STATEMENT, params, project=project)
    assert_plan(plan, never_scanned=('box_state',))
    assert 'box_state' in plan, plan
