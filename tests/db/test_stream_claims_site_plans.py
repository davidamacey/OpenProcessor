"""Plans of the stream-worker releases as the application role (needs PostgreSQL 18).

``stream_worker_claims`` is one row per worker kind and project, read by the primary key ``(worker_kind,
project_id)``; a release names the kind and either the project or the worker. ``worker_capabilities`` is keyed by
the worker id. The statements run in the deployment scope, as a worker runs them.
"""

from __future__ import annotations

import pytest
from _site_plan import assert_plan, bulk_projects, connect, run

from src.db.repos import stream_claims


pytestmark = pytest.mark.db

KIND = 'detection'
ME = 'detection@host-1'
PROJECTS = 5_000


@pytest.fixture(scope='module')
def world(pg):
    with connect(pg) as conn:
        projects = bulk_projects(conn, PROJECTS, 'sc')
        conn.execute(
            'INSERT INTO stream_worker_claims (worker_kind, project_id, worker_id, lease_expires_at) '
            "SELECT CASE WHEN n <= 50 THEN %s ELSE 'vlm' END, p, "
            "CASE WHEN n <= 50 THEN 'detection@host-' || n %% 5 ELSE 'vlm@host' END, "
            "now() + interval '1 minute' FROM unnest(%s::uuid[]) WITH ORDINALITY AS t(p, n)",
            (KIND, projects),
        )
        conn.execute(
            'INSERT INTO worker_capabilities (worker_id, queue, host, capabilities) '
            "SELECT 'w' || g, %s, 'h', '{}' FROM generate_series(1, %s) g",
            (KIND, PROJECTS),
        )
        conn.execute(
            'INSERT INTO worker_capabilities (worker_id, queue, host, capabilities) VALUES (%s, %s, %s, %s)',
            (ME, KIND, 'h', '{}'),
        )
        conn.execute('ANALYZE stream_worker_claims')
        conn.execute('ANALYZE worker_capabilities')
        owned = conn.execute(
            'SELECT project_id FROM stream_worker_claims WHERE worker_id = %s LIMIT 1', (ME,)
        ).fetchone()
        yield conn, owned[0]


def test_a_release_deletes_by_kind_and_project(world) -> None:
    conn, project = world
    found, plans = run(conn, None, lambda s: stream_claims.release(s, KIND, project, ME), sync=True)
    assert found is True
    # the project's own key and the fence's primary key are equally selective for one project
    assert (
        'pk_stream_worker_claims' in plans[0] or 'ix_stream_worker_claims_project_id' in plans[0]
    ), plans[0]
    assert_plan(plans[0], never_scanned=('stream_worker_claims',))


def test_releasing_all_reads_the_kind_prefix_of_the_key(world) -> None:
    conn, _ = world
    found, plans = run(conn, None, lambda s: stream_claims.release_all(s, KIND, ME), sync=True)
    assert found >= 1
    assert 'pk_stream_worker_claims' in plans[0], plans[0]
    assert_plan(plans[0], never_scanned=('stream_worker_claims',))


def test_forgetting_a_worker_deletes_by_its_key(world) -> None:
    conn, _ = world
    _, plans = run(conn, None, lambda s: stream_claims.forget_worker(s, ME), sync=True)
    assert 'worker_capabilities' in plans[0], plans[0]
    assert_plan(plans[0], never_scanned=('worker_capabilities',))
