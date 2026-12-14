"""Plans of the VLM usage counters as the application role (needs PostgreSQL 18).

``vlm_usage_hourly`` has one row per project, endpoint, source and hour. A call adds to its hour by an upsert on
that key; the spend reads one project's rows by the key prefix ``project_id`` among 100,000 rows of others.
"""

from __future__ import annotations

import datetime as dt
import uuid

import pytest
from _research_seed import make_project
from _site_plan import assert_plan, connect, run, run_real

from src.db.repos import vlm_usage
from src.domain.vlm_usage import VlmUsage


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

HOURS = 50_000


@pytest.fixture(scope='module')
def world(pg):
    with connect(pg) as conn:
        mine, other = make_project(conn, 'usage-a'), make_project(conn, 'usage-b')
        endpoint = conn.execute(
            'INSERT INTO config_documents (project_id, kind, name, current_revision, updated_by) '
            "VALUES (NULL, 'vlm_endpoint', %s, 1, 'test') RETURNING id",
            (f'ep-{uuid.uuid4().hex[:6]}',),
        ).fetchone()[0]
        for project in (mine, other):
            conn.execute(
                'INSERT INTO vlm_usage_hourly (project_id, endpoint_config_id, source, hour, requests, '
                "crops, prompt_tokens, completion_tokens, usage_missing) SELECT %s, %s, 'autolabel', "
                "date_trunc('hour', now()) - g * interval '1 hour', 1, 4, 10, 10, 0 "
                'FROM generate_series(1, %s) g',
                (project, endpoint, HOURS),
            )
        conn.execute('ANALYZE vlm_usage_hourly')
        yield conn, mine, endpoint


def test_a_call_is_added_to_its_hour_by_an_upsert_on_the_key(world) -> None:
    conn, project, endpoint = world
    usage = VlmUsage(prompt_tokens=5, completion_tokens=7, present=True)
    _, plans = run(
        conn,
        project,
        lambda s: vlm_usage.record_vlm_usage(s, project, endpoint, 'autolabel', 3, usage),
        sync=True,
    )
    assert 'Conflict Arbiter Indexes' in plans[0], plans[0]


def test_the_spend_since_reads_the_project_key_prefix(world) -> None:
    conn, project, _ = world
    since = dt.datetime.now(dt.UTC) - dt.timedelta(hours=24)
    found, plans = run_real(
        conn, project, lambda s: vlm_usage.crops_since(s, project, ['autolabel'], since)
    )
    assert found in {4 * 23, 4 * 24}
    assert_plan(plans[0], never_scanned=('vlm_usage_hourly',))
