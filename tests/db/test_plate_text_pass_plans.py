"""Plans of the two statements of the library's plate pass (pending the wave run: needs PostgreSQL 18).

Each statement is explained as the application role under row-level security (``_app_plan``), on a project of
100,000 photos with a car item each and two accepted plate boxes per item, beside another project's rows
(``_plan_seed``), for a page of 100 photos: the vehicles are read through ``ix_item_state_photo_rank`` and the
photos by primary key, the boxes through the same index and ``uq_box_state_item_box``; no large table is read
by a sequential scan. The work lists of the two analysers are ``photos_needing``'s, planned by their own module.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse, library, neighbour
from _research_seed import make_project
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy.dialects import postgresql

from src.config.library_plates import PLATE_READ_MIN_PX, VEHICLE_CLASSES
from src.config.plate_text import PLATE_DETECTOR_MODEL
from src.db.repos.library_text_box_reads import TEXT_BOXES_SQL, VEHICLES_SQL
from src.db.repos.region_text_reread import TYPED_SOURCES


pytestmark = pytest.mark.db

LARGE = ('photos', 'item_state', 'box_state')
PAGE = 100


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    project = make_project(conn, f'platepass-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    other = neighbour(conn)
    conn.execute(
        "UPDATE item_state SET detector_class_name = 'car' WHERE project_id = ANY(%s)",
        ([project, other],),
    )
    conn.execute(
        'SET session_replication_role = replica'
    )  # the boxes name keys of no region_boxes row
    for owner in (project, other):
        conn.execute(
            'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, detector, score, '
            "ordinal, box_key) SELECT i.project_id, i.item_key, 'b' || o, '{0.1,0.1,0.2,0.2}'::real[], "
            "'accepted', 'plate_detector', 0.9 - o / 10.0, o, o FROM items i "
            'CROSS JOIN generate_series(0, 1) o WHERE i.project_id = %s',
            (owner,),
        )
    conn.execute('SET session_replication_role = origin')
    analyse(conn, 'photos', 'items', 'item_state', 'box_state')
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
            (project, PAGE),
        )
    ]
    return {'project': str(project), 'keys': keys}


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def planner(pg: Any) -> Any:
    """``(connection, project, page of photo keys)``."""
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        conn.execute('SET jit = off')
        yield conn, uuid.UUID(handle['project']), handle['keys']


def _plan(planner: Any, statement: Any, extra: dict[str, Any]) -> str:
    conn, project, keys = planner
    compiled = statement.compile(dialect=postgresql.psycopg.dialect())
    params = {**compiled.params, 'project': project, 'photos': keys, **extra}
    rows = app_explain(conn, 'EXPLAIN ' + str(compiled), params, project=project).fetchall()
    return '\n'.join(r[0] for r in rows)


def test_the_vehicles_of_a_page_are_read_by_the_photo_index(planner: Any) -> None:
    plan = _plan(planner, VEHICLES_SQL, {'classes': list(VEHICLE_CLASSES)})

    assert 'ix_item_state_photo_rank' in plan, plan
    for table in LARGE:
        assert f'Seq Scan on {table}' not in plan, plan


@pytest.mark.parametrize('min_px', [PLATE_READ_MIN_PX, 0.0])
def test_the_stored_plate_boxes_of_a_page_are_read_by_the_photo_and_box_indexes(
    planner: Any, min_px: float
) -> None:
    """At the read floor (the boxes read) and with none (the photos holding only plates under it)."""
    plan = _plan(
        planner,
        TEXT_BOXES_SQL,
        {'detector': PLATE_DETECTOR_MODEL, 'typed': list(TYPED_SOURCES), 'min_px': min_px},
    )

    assert 'ix_item_state_photo_rank' in plan, plan
    assert 'uq_box_state_item_box' in plan, plan
    for table in LARGE:
        assert f'Seq Scan on {table}' not in plan, plan
