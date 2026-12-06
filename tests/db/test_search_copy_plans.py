"""Plan of the word-search copy refresh, with the text read on a photo's objects (pending the wave run: needs PostgreSQL 18).

The refresh statement of ``src.db.repos.search_copy`` is explained as the application role under row-level security
(``_app_plan``) on a project of 100,000 photos beside a neighbour project. The photos come from the bound keys, the
title, caption, keyword and whole-photo text parts by their indexes (``ix_text_lines_photo_key``,
``ix_membership_state_subject``), and the box readings by ``ix_items_photo_key`` on the photo, then
``uq_box_state_item_box`` on each item: no table of the library is read by a sequential scan.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse, boxes, detections_and_results, library, neighbour
from _research_seed import make_project
from sqlalchemy.dialects import postgresql

from src.db.repos.search_copy import _REFRESH


pytestmark = pytest.mark.db

LARGE = ('photos', 'items', 'box_state', 'text_lines', 'membership_state', 'photo_state')
KEYS = [5, 500, 50_000]


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'searchcopy-{uuid.uuid4().hex[:8]}')
        library(conn, project)
        neighbour(conn, photos=200_000)
        boxes(conn, project, detections_and_results(conn, project))
        conn.execute(
            "UPDATE box_state SET text = 'AB12CD', text_fold = 'AB12CD' WHERE project_id = %s",
            (project,),
        )
        analyse(conn, 'photos', 'items', 'box_state', 'text_lines')
        yield conn, project


def test_the_refresh_reads_the_box_readings_of_a_photo_by_the_item_and_box_indexes(
    planner: Any,
) -> None:
    conn, project = planner
    compiled = _REFRESH.compile(dialect=postgresql.psycopg.dialect())

    plan = '\n'.join(
        r[0]
        for r in app_explain(
            conn, 'EXPLAIN ' + str(compiled), {**compiled.params, 'keys': KEYS}, project=project
        ).fetchall()
    )

    assert 'ix_items_photo_key' in plan, plan
    assert 'uq_box_state_item_box' in plan, plan
    for table in LARGE:
        assert f'Seq Scan on {table}' not in plan, plan
