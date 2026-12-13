"""Plan of the failures page of a bulk-ingest run (pending the wave run: needs PostgreSQL 18).

``GET /ingest/bulk/{run_id}/failures`` reads the files one run left failed, by file key, from just after the
last key served (``failures_statement``: keyset on ``file_key``, never OFFSET). Run as the application role
under row-level security (``_app_plan``), against a source of 100,000 files, 10,000 of them failed in the
run, beside a neighbour source of 100,000: the plan must read the source by an index of
``ingest_source_files``, hold no sequential scan of the table, no OFFSET and no JIT section; the rows it
reads are bounded by the limit (the keyset begins the read after the last key served).
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _research_seed import make_project
from sqlalchemy.dialects import postgresql

from src.db.repos.ingest_sources import failures_statement


pytestmark = pytest.mark.db

FILES = 100_000
FAILED = 10_000
LIMIT = 101


@pytest.fixture(scope='module')
def seeded(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'fail-{uuid.uuid4().hex[:8]}')
        job = uuid.uuid4()
        # the run's job row is not what is measured: foreign keys are off for this seeding connection only
        conn.execute('SET session_replication_role = replica')
        ids = []
        for name in ('main', 'neighbour'):
            row = conn.execute(
                'INSERT INTO ingest_sources (project_id, name, kind, config, schedule) '
                "VALUES (%s, %s, 'folder', '{\"path\": \"/x\"}'::jsonb, '{}'::jsonb) RETURNING id",
                (project, name),
            ).fetchone()
            assert row is not None
            ids.append(row[0])
            conn.execute(
                'INSERT INTO ingest_source_files (source_id, file_key, status, attempts, error, job_id) '
                "SELECT %(s)s, 'f/' || lpad(g::text, 6, '0') || '.jpg', "
                "CASE WHEN g <= %(failed)s THEN 'failed' ELSE 'done' END, 1, '[decode_failed] broke', %(job)s "
                'FROM generate_series(1, %(n)s) g',
                {'s': row[0], 'failed': FAILED, 'n': FILES, 'job': job},
            )
        conn.execute('ANALYZE ingest_source_files')
        yield conn, project, ids[0], job


def _plan(conn: Any, project: Any, source: Any, job: Any, after: Any) -> list[dict[str, Any]]:
    compiled = failures_statement(source, job, after, LIMIT).compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    raw = app_explain(
        conn, 'EXPLAIN (FORMAT JSON) ' + str(compiled), compiled.params, project=project
    ).fetchone()[0]
    return raw if isinstance(raw, list) else json.loads(raw)


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


@pytest.mark.parametrize('after', [None, ['f/005000.jpg']])
def test_a_page_of_run_failures_reads_the_source_by_index_without_offset(seeded, after) -> None:
    conn, project, source, job = seeded
    plan = _plan(conn, project, source, job, after)
    nodes = list(_nodes(plan[0]['Plan']))
    scans = [n for n in nodes if n.get('Relation Name') == 'ingest_source_files']
    assert scans, plan
    for node in scans:
        assert node['Node Type'] != 'Seq Scan', plan
    assert 'JIT' not in plan[0], plan
    assert 'OFFSET' not in json.dumps(plan).upper(), plan
    assert not any(n['Node Type'] == 'Limit' and n.get('Plan Rows', 0) > LIMIT for n in nodes), plan
