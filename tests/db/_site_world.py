"""A library of 30,000 photos with items, region results, boxes and the item summary, beside a neighbour's.

The seed of the plan tests of the SQL sites of ``src/db/repos`` that read items, boxes and region results
(``scripts/codegen/check_plan_coverage.py``). One recipe, so every module that declares
``PG_SEED = Seed(item_world_seed, defer_foreign_keys=ITEM_WORLD_TABLES)`` shares one cached template.
"""

from __future__ import annotations

import uuid
from typing import Any

from _item_read_support import fill_item_summary
from _plan_seed import analyse, boxes, detections_and_results, library, neighbour
from _research_seed import make_project
from fixtures.seed_cache import seed_handle


ROWS = 30_000
ITEM_WORLD_TABLES = (
    'photos',
    'items',
    'item_state',
    'box_state',
    'region_boxes',
    'analysers',
    'detections',
    'item_region_results',
)


def item_world_seed(conn: Any) -> dict[str, Any]:
    project = make_project(conn, f'site-{uuid.uuid4().hex[:8]}')
    library(conn, project, ROWS)
    det = detections_and_results(conn, project)
    boxes(conn, project, det)
    other = neighbour(conn, ROWS, results=True)
    for p in (project, other):
        fill_item_summary(conn, p)
    conn.execute('VACUUM ANALYZE sum_items')
    analyse(
        conn,
        'photos',
        'items',
        'item_state',
        'detections',
        'item_region_results',
        'box_state',
        'region_boxes',
    )
    return {'project': str(project), 'analyser': det}


def world_of(pg: Any, seed: Any) -> uuid.UUID:
    return uuid.UUID(seed_handle(pg, seed)['project'])
