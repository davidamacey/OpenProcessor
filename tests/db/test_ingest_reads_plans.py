"""Plans of the ingest routes' reads on the record (pending the wave run: needs PostgreSQL 18).

``GET /ingest/status`` reads the photo counts (the summary view; one run's photos by
``ix_photos_run_tag``; the last 14 days by ``ix_photos_created_brin``, a BRIN on ``created_at`` alone: it narrows the read to
the blocks of the last 14 days of every project, then ``project_id`` filters them), ``POST /ingest/path_lookup``
and the object ingest read a photo by its client identifier (``ix_photos_source_identifier``), path_lookup also by the key of a
source-folder file (``ix_photos_storage_key``), and
``GET /ingest/region_drain`` counts the pending region results (``ix_item_region_results_pending``).
Each holds no sequential scan of ``photos``, ``items`` or ``item_region_results``. Following
``test_capture_record_plans.py``: against ``OP_CH2_SEED_PROJECT`` when it names a project, else a
project of our own at the size a library holds (``_plan_seed``), no planner option set.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import NEIGHBOUR_PHOTOS, detections_and_results, library, neighbour
from _research_seed import make_project
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy.dialects import postgresql

from src.db.repos.items import pending_region_counts_statement
from src.db.repos.photos import (
    ingest_summary_days_statement,
    ingest_summary_sources_statement,
    known_source_identifiers_statement,
    known_storage_keys_statement,
)


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
PENDING = ['pending_detection', 'pending_verification']


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'ing-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    detections_and_results(conn, project)
    neighbour(conn, results=True, photos=NEIGHBOUR_PHOTOS, spread=True)
    conn.execute(
        'INSERT INTO sum_photos (project_id, source, located, n) '
        'SELECT project_id, source, false, count(*) FROM photos GROUP BY 1, 2'
    )
    # an append-only table lies in the order the rows arrived, which is what a BRIN needs to narrow
    # a time range; the seed wrote one project after another, so put the heap in time order
    conn.execute('CREATE INDEX tmp_photos_created ON photos (created_at)')
    conn.execute('CLUSTER photos USING tmp_photos_created')
    conn.execute('DROP INDEX tmp_photos_created')
    conn.execute('VACUUM ANALYZE photos')  # summarises the BRIN ranges of the rewritten rows
    conn.execute('ANALYZE')
    return {'project': str(project)}


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        'photos',
        'items',
        'item_state',
        'item_region_results',
        'detections',
        'sum_photos',
    ),
)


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
        handle = seed_handle(pg, PG_SEED)
        yield conn, uuid.UUID(handle['project'])


def _explain(conn: Any, statement: Any) -> str:
    compiled = statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    plan = app_explain(conn, 'EXPLAIN ' + str(compiled), compiled.params)
    return '\n'.join(r[0] for r in plan.fetchall())


LARGE = ('photos', 'items', 'item_state', 'item_region_results', 'detections')
"""The tables that hold a row per photo or item. The summary tables and ``project_classes`` hold a
handful of rows a project, so a sequential scan of one is the right plan."""


def _assert_indexed(plan: str, *indexes: str) -> None:
    assert any(i in plan for i in indexes), plan
    for table in LARGE:
        assert f'Seq Scan on {table}' not in plan, plan


def test_the_status_total_reads_the_summary_not_the_photos(planner) -> None:
    conn, project = planner
    plan = _explain(conn, ingest_summary_sources_statement(project, None))
    _assert_indexed(plan, 'sum_photos')
    assert 'on photos' not in plan, plan


def test_a_runs_counts_read_the_run_tag_index(planner) -> None:
    conn, project = planner
    _assert_indexed(
        _explain(conn, ingest_summary_sources_statement(project, 'run-1')), 'ix_photos_run_tag'
    )
    _assert_indexed(
        _explain(conn, ingest_summary_days_statement(project, 'run-1')), 'ix_photos_run_tag'
    )


def test_the_last_fourteen_days_read_the_time_index(planner) -> None:
    conn, project = planner
    plan = _explain(conn, ingest_summary_days_statement(project, None))
    _assert_indexed(plan, 'ix_photos_created_brin')
    assert 'ix_photos_storage_key' not in plan, plan


def test_the_identifier_lookup_reads_the_identifier_index(planner) -> None:
    conn, project = planner
    plan = _explain(conn, known_source_identifiers_statement(project, ['a', 'b']))
    _assert_indexed(plan, 'ix_photos_source_identifier')


def test_the_storage_key_lookup_reads_the_storage_key_index(planner) -> None:
    conn, project = planner
    plan = _explain(
        conn, known_storage_keys_statement(project, ['source/a/x.jpg', 'source/a/y.jpg'])
    )
    _assert_indexed(plan, 'ix_photos_storage_key')


def test_the_pending_count_reads_the_pending_index(planner) -> None:
    conn, project = planner
    plan = _explain(conn, pending_region_counts_statement(project, PENDING, []))
    _assert_indexed(plan, 'ix_item_region_results_pending')


def test_the_scoped_pending_count_checks_class_and_proposal_by_key(planner) -> None:
    conn, project = planner
    plan = _explain(conn, pending_region_counts_statement(project, PENDING, ['car']))
    _assert_indexed(plan, 'ix_item_region_results_pending')
