"""Plan of the failed-objects page of an ingest source (pending the wave run: needs PostgreSQL 18).

``GET /ingest/sources/{id}/errors`` reads the failed rows of one source, newest first, from just after the
last row served (``errors_statement``: keyset on ``(updated_at, file_key)``, never OFFSET). Run as the
application role under row-level security (``_app_plan``), against a source of 100,000 files, 10,000 of them
failed, beside a neighbour source of 100,000: the plan must read the source by an index of
``ingest_source_files`` (the primary key leads with ``source_id``), hold no sequential scan of the table, no
OFFSET and no JIT section. With 0050 the partial index ``ix_ingest_source_files_failed`` serves it, with no
separate sort node. Its row count is bounded by the limit.
"""

from __future__ import annotations

import datetime as dt
import json
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _research_seed import make_project
from sqlalchemy.dialects import postgresql

from src.db.repos.ingest_sources import errors_statement


pytestmark = pytest.mark.db

FILES = 100_000
FAILED = 10_000


@pytest.fixture(scope='module')
def seeded(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'errs-{uuid.uuid4().hex[:8]}')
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
                'INSERT INTO ingest_source_files (source_id, file_key, status, attempts, error, updated_at) '
                "SELECT %(s)s, 'f/' || g || '.jpg', CASE WHEN g <= %(failed)s THEN 'failed' ELSE 'done' END, "
                "1, '[decode_failed] broke', now() - (g || ' seconds')::interval "
                'FROM generate_series(1, %(n)s) g',
                {'s': row[0], 'failed': FAILED, 'n': FILES},
            )
        conn.execute('ANALYZE ingest_source_files')
        yield conn, project, ids[0]


def _plan(conn: Any, project: Any, source: Any, after: Any) -> list[dict[str, Any]]:
    compiled = errors_statement(source, after, 21).compile(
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


def _cursor_in_the_data() -> tuple[dt.datetime, str]:
    """The key of row 5,000 of 10,000 (rows are ``g`` seconds old): a page from the middle of the failures."""
    return dt.datetime.now(dt.UTC) - dt.timedelta(seconds=5_000), 'f/5000.jpg'


@pytest.mark.parametrize('after', [None, 'cursor'])
def test_a_page_of_failures_reads_the_source_by_index(seeded, after) -> None:
    conn, project, source = seeded
    plan = _plan(conn, project, source, _cursor_in_the_data() if after else None)
    nodes = list(_nodes(plan[0]['Plan']))
    scans = [n for n in nodes if n.get('Relation Name') == 'ingest_source_files']
    assert scans, plan
    for node in scans:
        assert node['Node Type'] != 'Seq Scan', plan
        assert node.get('Index Name') == 'ix_ingest_source_files_failed', plan
    assert not any(n['Node Type'] == 'Sort' for n in nodes), plan
    assert 'JIT' not in plan[0], plan
    assert not any(n['Node Type'] == 'Limit' and n.get('Plan Rows', 0) > 21 for n in nodes), plan
