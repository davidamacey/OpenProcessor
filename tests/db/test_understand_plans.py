"""Plans of the statements chapter 10 adds (pending the wave run: needs PostgreSQL 18).

Each lane appends one function for each statement it adds. Every plan is explained as the application
role under row-level security (``_app_plan``) and must name its index, hold no JIT section and no
sequential scan of a large table.
"""

from __future__ import annotations

import pytest
from _app_plan import app_explain, as_app


pytestmark = pytest.mark.db

__all__ = ['app_explain', 'as_app']


# --- lane B10a: the two indexes of revision 0032 ----------------------------------------------------------

CAPTURE_ROWS = 500_000
JOB_ROWS = 200_000
JOBS_WITH_RESULT = 2_000

# the statement as L-Q1 runs it (U4): a loose index scan over the library's (make, model) pairs
CAMERA_PAIRS = (
    'WITH RECURSIVE pairs AS ('
    '(SELECT camera_make, camera_model FROM photo_capture '
    'WHERE project_id = %(p)s AND camera_model IS NOT NULL ORDER BY camera_make, camera_model LIMIT 1) '
    'UNION ALL '
    'SELECT n.camera_make, n.camera_model FROM pairs, LATERAL ('
    'SELECT camera_make, camera_model FROM photo_capture '
    'WHERE project_id = %(p)s AND camera_model IS NOT NULL '
    'AND (camera_make, camera_model) > (pairs.camera_make, pairs.camera_model) '
    'ORDER BY camera_make, camera_model LIMIT 1) n) '
    'SELECT camera_make, camera_model FROM pairs'
)
# the statement as L-J2 runs it (clear_short_lived_results), deployment-wide
CLEAR_RESULTS = (
    'SELECT id FROM jobs WHERE kind = ANY(%(kinds)s) AND status = ANY(%(terminal)s) '
    "AND finished_at < now() - interval '7 days' AND result IS NOT NULL"
)


@pytest.fixture(scope='module')
def seeded_conn(pg):
    import uuid

    import psycopg
    from _plan_seed import analyse
    from _research_seed import make_project
    from _storage_seed import analyser

    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'u10-{uuid.uuid4().hex[:8]}')
        other = make_project(conn, f'u10-{uuid.uuid4().hex[:8]}')
        det = analyser(conn)
        conn.execute('SET session_replication_role = replica')
        for owner, base in ((project, 0), (other, 10_000_000)):
            conn.execute(
                'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, '
                'camera_make, camera_model) SELECT %(b)s + g, %(p)s, %(a)s, %(s)s, '
                "'MAKE-' || (g %% 12), 'MODEL-' || (g %% 40) FROM generate_series(1, %(n)s) g",
                {'p': owner, 'b': base, 'a': det, 's': 'ok', 'n': CAPTURE_ROWS // 2},
            )
        conn.execute(
            'INSERT INTO jobs (kind, queue, status, max_queue_wait, requested_by, finished_at, result) '
            "SELECT 'kind-' || (g %% 8), 'jobs', 'completed', interval '1 hour', 'test', "
            "now() - interval '30 days' + g * interval '1 second', "
            "CASE WHEN g %% %(every)s = 0 THEN '{}'::jsonb END FROM generate_series(1, %(n)s) g",
            {'n': JOB_ROWS, 'every': JOB_ROWS // JOBS_WITH_RESULT},
        )
        conn.execute('RESET session_replication_role')
        conn.execute('VACUUM (ANALYZE) photo_capture')
        conn.execute('VACUUM (ANALYZE) jobs')
        analyse(conn, 'photo_capture', 'jobs')
        yield conn, project


def _plan(conn, statement, params, project):
    rows = app_explain(conn, 'EXPLAIN ' + statement, params, project=project)
    return '\n'.join(r[0] for r in rows.fetchall())


def test_u4_the_camera_pairs_are_an_index_only_scan_of_the_camera_index(seeded_conn) -> None:
    conn, project = seeded_conn
    found = _plan(conn, CAMERA_PAIRS, {'p': project}, project)
    assert 'Index Only Scan using ix_photo_capture_camera on photo_capture' in found, found
    assert 'Seq Scan on photo_capture' not in found, found


def test_j2_the_clear_of_short_lived_results_reads_the_result_age_index(seeded_conn) -> None:
    conn, _ = seeded_conn
    params = {'kinds': ['kind-1', 'kind-2'], 'terminal': ['completed', 'failed']}
    found = _plan(conn, CLEAR_RESULTS, params, None)
    assert 'ix_jobs_result_age' in found, found
    assert 'Seq Scan on jobs' not in found, found
