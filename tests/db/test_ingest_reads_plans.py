"""Plans of the ingest routes' reads on the record (pending the wave run: needs PostgreSQL 18).

``GET /ingest/status`` reads the photo counts (the summary view; one run's photos by
``ix_photos_run_tag``; the last 14 days by ``ix_photos_created_brin``, a BRIN on ``created_at`` alone: it narrows the read to
the blocks of the last 14 days of every project, then ``project_id`` filters them), ``POST /ingest/path_lookup``
and the object ingest read a photo by its client identifier (``ix_photos_source_identifier``), and
``GET /ingest/region_drain`` counts the pending region results (``ix_item_region_results_pending``).
Each holds no sequential scan of ``photos``, ``items`` or ``item_region_results``. Following
``test_capture_record_plans.py``: against ``OP_CH2_SEED_PROJECT`` when it names a project, else a
small project of our own with ``enable_seqscan = off``.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import _storage_seed as seed
import psycopg
import pytest
from _research_seed import make_project
from sqlalchemy.dialects import postgresql

from src.db.repos.items import pending_region_counts_statement
from src.db.repos.photos import (
    ingest_summary_days_statement,
    ingest_summary_sources_statement,
    known_source_identifiers_statement,
)


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
PENDING = ['pending_detection', 'pending_verification']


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
        project = make_project(conn, f'ing-{uuid.uuid4().hex[:8]}')
        for n in range(3):
            seed.photo(conn, project, f'p{n}')
        conn.execute('ANALYZE')
        conn.execute('SET enable_seqscan = off')
        yield conn, project


def _explain(conn: Any, statement: Any) -> str:
    compiled = statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    plan = conn.execute('EXPLAIN ' + str(compiled), compiled.params)
    return '\n'.join(r[0] for r in plan.fetchall())


def _assert_indexed(plan: str, *indexes: str) -> None:
    assert any(i in plan for i in indexes), plan
    assert 'Seq Scan' not in plan, plan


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
    if not SEED_PROJECT:
        # on three rows any index of the project is as cheap as the time index; seven months of
        # photos added in time order (BRIN reads blocks by their minimum and maximum, so the table
        # must be in time order, as an append-only table is) make the last 14 days a narrow range
        conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, '
            'height, frame, decode_route, source, created_at) '
            "SELECT %s, gen_random_uuid(), decode(md5(n::text), 'hex'), 'days/' || n, 10, 640, 480, "
            "1, 'gpu', 'test', now() - (20000 - n) * interval '15 minutes' "
            'FROM generate_series(1, 20000) AS n ORDER BY n',
            (project,),
        )
        conn.execute('ANALYZE photos')
    plan = _explain(conn, ingest_summary_days_statement(project, None))
    _assert_indexed(plan, 'ix_photos_created_brin')
    assert 'ix_photos_storage_key' not in plan, plan


def test_the_identifier_lookup_reads_the_identifier_index(planner) -> None:
    conn, project = planner
    plan = _explain(conn, known_source_identifiers_statement(project, ['a', 'b']))
    _assert_indexed(plan, 'ix_photos_source_identifier')


def test_the_pending_count_reads_the_pending_index(planner) -> None:
    conn, project = planner
    plan = _explain(conn, pending_region_counts_statement(project, PENDING, []))
    _assert_indexed(plan, 'ix_item_region_results_pending')


def test_the_scoped_pending_count_checks_class_and_proposal_by_key(planner) -> None:
    conn, project = planner
    plan = _explain(conn, pending_region_counts_statement(project, PENDING, ['car']))
    _assert_indexed(plan, 'ix_item_region_results_pending')
