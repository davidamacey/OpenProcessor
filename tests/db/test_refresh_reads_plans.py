"""The cluster refresh's recent-photo read (lane S9e-i; pending the wave run: needs PostgreSQL 18).

``photo_added_since`` asks whether the project stored a photo within the settle window, as one ``EXISTS``
over ``ix_photos_created_brin`` (a BRIN on ``created_at``: it narrows the read to the blocks of the window,
then ``project_id`` filters them), the shape of ``ingest_summary_days_statement``. The plan holds no
sequential scan of ``photos``. Following ``test_ingest_reads_plans.py``: against ``OP_CH2_SEED_PROJECT``
when it names a project, else a project of our own at the size a library holds (``_plan_seed``) with a
neighbour's photos beside it, no planner option set. The answer is also checked per project.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import NEIGHBOUR_PHOTOS, library, neighbour, photos_only
from _research_seed import make_project
from sqlalchemy.dialects import postgresql

from src.db.repos.photos import photo_added_since_statement


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
SETTLE_S = 240
"""Twice the default beat interval, the window the tick passes."""


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            yield conn, row[0]
            return
        project = make_project(conn, f'ref-{uuid.uuid4().hex[:8]}')
        library(conn, project)
        other = neighbour(conn, results=False, photos=NEIGHBOUR_PHOTOS)
        # the neighbour's photos were stored long ago: the settle window holds only the project's newest
        conn.execute(
            "UPDATE photos SET created_at = created_at - interval '2 days' WHERE project_id = %s",
            (other,),
        )
        conn.execute('VACUUM ANALYZE photos')  # summarises the BRIN ranges of the rewritten rows
        yield conn, project


def _compiled(statement: Any) -> Any:
    return statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )


def test_the_recent_photo_read_uses_the_time_index_and_no_sequential_scan(planner: Any) -> None:
    conn, project = planner
    compiled = _compiled(photo_added_since_statement(project, SETTLE_S))
    plan = '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + str(compiled), compiled.params))
    assert 'ix_photos_created_brin' in plan, plan
    assert 'Seq Scan on photos' not in plan, plan


def test_only_the_projects_own_recent_photos_count(planner: Any) -> None:
    if SEED_PROJECT:
        pytest.skip('the gate reads one project as it is')
    conn, _project = planner
    other = make_project(conn, f'ref-{uuid.uuid4().hex[:8]}')
    photos_only(conn, other, 3)  # stored now: recent for the other project only
    quiet = make_project(conn, f'ref-{uuid.uuid4().hex[:8]}')

    def recent(who: uuid.UUID, seconds: int) -> bool:
        compiled = _compiled(photo_added_since_statement(who, seconds))
        return bool(conn.execute(str(compiled), compiled.params).fetchone()[0])

    assert recent(other, SETTLE_S) is True
    assert recent(quiet, SETTLE_S) is False
    # a window reaches back from now: photos stored an hour ago are outside a minute, inside two hours
    aged = make_project(conn, f'ref-{uuid.uuid4().hex[:8]}')
    photos_only(conn, aged, 3)
    conn.execute(
        "UPDATE photos SET created_at = now() - interval '1 hour' WHERE project_id = %s", (aged,)
    )
    assert recent(aged, 60) is False
    assert recent(aged, 2 * 3600) is True
