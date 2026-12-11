"""``op.periodic.cluster_refresh``: starts ``cluster_run`` (never ``autolabel``) for a project when
the item pool grew past the profile's growth rule and ingest is quiet, and only when a ``cluster``
consumer is live (a fresh ``worker_capabilities`` row) and no assist loop holds the clusters.

The schedule's own rules (deferral, backoff, coalescing) are pinned in
``tests/curation/test_cluster_refresh_schedule.py``; this file runs the tick on a real database.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _item_read_support import seed_items
from _vector_world import _space, new_project
from fixtures.job_rows import sql

from src.core.exceptions import RequestRejectedError
from src.domain.embedding_spaces import Target
from src.services.curation.assist_loop import service as assist_service
from src.services.periodic import cluster_refresh
from src.services.periodic.runner import run_periodic


pytestmark = [
    pytest.mark.db,
    pytest.mark.usefixtures('pg_registry', 'job_env', 'producer', 'wakes'),
]

DEFER = 1800.0
GROWTH_THRESHOLD = 200  # the default profile's ``growth_threshold``
ITEMS = 250


class FakeSpace:
    vector_field = 'pe_embedding'


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, pg) -> None:
    """No search client is registered: the tick decides from the record alone."""
    sql(pg, 'DELETE FROM worker_capabilities')

    async def space(target: Target) -> FakeSpace:
        assert target is Target.ITEM
        return FakeSpace()

    monkeypatch.setattr(cluster_refresh, 'embedding_space', space)


def make_project(pg, pool: int = 100) -> uuid.UUID:
    """A project whose primary item space holds a vector for ``pool`` unvalidated items (the pool
    the next run would fit); ``ITEMS`` items exist so ``grow_pool`` can raise it. Its photos were
    stored a day ago, so no ingest is recent."""
    project = new_project()
    sql(pg, "UPDATE projects SET status = 'active' WHERE id = %s", project)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        seed_items(conn, project, ITEMS)
        conn.execute(
            'UPDATE item_state SET class_validated = false WHERE project_id = %s', (project,)
        )
        conn.execute(
            "UPDATE photos SET created_at = now() - interval '1 day' WHERE project_id = %s",
            (project,),
        )
    grow_pool(pg, project, pool)
    return project


def grow_pool(pg, project: uuid.UUID, pool: int) -> None:
    """Give the first ``pool`` items (by key) a vector in the primary item space."""
    space = _space(project, Target.ITEM)
    sql(
        pg,
        f'INSERT INTO {space.vector_table} (subject_key, project_id, input_rev, embedding) '
        f'SELECT s.item_key, s.project_id, 0, CAST(CAST(array(SELECT random()::real '
        f'FROM generate_series(1, {int(space.dim)}) WHERE s.item_key IS NOT NULL) '
        f'AS vector({int(space.dim)})) AS halfvec({int(space.dim)})) '
        'FROM (SELECT item_key, project_id FROM item_state WHERE project_id = %s '
        'ORDER BY item_key LIMIT %s) s ON CONFLICT DO NOTHING',
        project,
        pool,
    )


def ingest_now(pg, project: uuid.UUID) -> None:
    """One photo of the project stored just now."""
    sql(
        pg,
        'UPDATE photos SET created_at = now() WHERE photo_key = '
        '(SELECT min(photo_key) FROM photos WHERE project_id = %s)',
        project,
    )


def consumer(pg, *, age: str = '0 seconds') -> None:
    sql(
        pg,
        'INSERT INTO worker_capabilities (worker_id, queue, host, capabilities, seen_at) '
        "VALUES ('cluster@h', 'cluster', 'h', '{}', now() - %s::interval) "
        'ON CONFLICT (worker_id) DO UPDATE SET seen_at = excluded.seen_at',
        age,
    )


def built(pg, project, n_items: int, status: str = 'ready') -> None:
    sql(
        pg,
        'INSERT INTO cluster_partitions (project_id, target, level, embedding_field, '
        'embedding_model, preprocess_id, method, method_version, params, pool_filter, '
        'input_digest, seed, backend, backend_detail, status, n_items, created_by) VALUES '
        "(%s, 'item', 'class', 'pe_embedding', 'pe@v1', 'p', 'ivf', '1', '{}', '{}', 'd', 1, "
        "'cpu', '{}', %s, %s, 'test')",
        project,
        status,
        n_items,
    )


def runs(pg, project) -> list[tuple[Any, ...]]:
    return sql(
        pg,
        "SELECT status, queue, requested_by, params FROM jobs WHERE kind = 'cluster_run' "
        'AND project_id = %s',
        project,
    )


def tick(now: float = 10_000.0) -> Any:
    return run_periodic('cluster_refresh', cluster_refresh.tick(now=now))


def test_growth_past_the_threshold_with_a_live_consumer_starts_one_cluster_run(pg, world) -> None:
    project = make_project(pg)
    consumer(pg)
    tick()
    tick(10_060.0)  # the live run keeps the second tick from starting another
    [(status, queue, by, params)] = runs(pg, project)
    assert (status, queue, by) == ('queued', 'cluster', 'beat')
    assert params['target'] == 'item'
    assert params['scope_key'] == 'item:class:pe_embedding'
    assert sql(pg, "SELECT count(*) FROM jobs WHERE kind = 'autolabel'")[0][0] == 0


def test_no_live_cluster_consumer_starts_nothing(pg, world) -> None:
    project = make_project(pg)
    tick()
    assert runs(pg, project) == []
    consumer(pg, age='10 minutes')  # a row that stopped refreshing is not a consumer
    tick()
    assert runs(pg, project) == []


def test_growth_below_the_threshold_of_the_newest_partition_starts_nothing(pg, world) -> None:
    project = make_project(pg)
    consumer(pg)
    built(pg, project, 50)  # the pool is 100: a growth of 50, under the threshold
    tick()
    assert runs(pg, project) == []
    grow_pool(pg, project, 50 + GROWTH_THRESHOLD)
    tick()  # the pool moved since the last tick: not quiet yet
    assert runs(pg, project) == []
    tick()
    assert len(runs(pg, project)) == 1


def test_recent_ingest_defers_until_the_deferral_ends(pg, world) -> None:
    project = make_project(pg)
    consumer(pg)
    ingest_now(pg, project)
    tick(10_000.0)
    assert runs(pg, project) == []
    tick(10_000.0 + DEFER - 1)
    assert runs(pg, project) == []
    tick(10_000.0 + DEFER)  # the clock the first tick stored carries over to later ticks
    assert len(runs(pg, project)) == 1


def photos_stored_ago(pg, project: uuid.UUID, seconds: int) -> None:
    sql(
        pg,
        "UPDATE photos SET created_at = now() - %s * interval '1 second' WHERE project_id = %s",
        seconds,
        project,
    )


def test_a_new_project_starts_its_first_run_one_tick_after_its_last_photo(pg, world) -> None:
    project = make_project(pg)
    consumer(pg)
    photos_stored_ago(pg, project, 150)  # past one tick (120 s), inside two
    tick()
    assert len(runs(pg, project)) == 1


def test_a_clustered_project_still_waits_two_ticks_for_its_ingest_to_settle(pg, world) -> None:
    project = make_project(pg)
    consumer(pg)
    built(pg, project, 50)
    grow_pool(pg, project, 50 + GROWTH_THRESHOLD)
    photos_stored_ago(pg, project, 150)
    tick()
    tick()  # the pool is flat now; only the settle window still holds the run back
    assert runs(pg, project) == []


def test_items_waiting_for_the_region_stage_defer_until_the_deferral_ends(pg, world) -> None:
    project = make_project(pg)
    consumer(pg)
    sql(
        pg,
        'INSERT INTO sum_region (project_id, class_id, region_status, region_validated, '
        "region_verifier, n) VALUES (%s, 0, 'pending_detection', false, '', 5)",
        project,
    )
    tick(10_000.0)
    assert runs(pg, project) == []
    tick(10_000.0 + DEFER - 1)
    assert runs(pg, project) == []
    tick(10_000.0 + DEFER)
    assert len(runs(pg, project)) == 1


def test_a_live_assist_loop_holds_the_refresh(pg, world, monkeypatch) -> None:
    project = make_project(pg)
    consumer(pg)

    async def held(_session: Any) -> None:
        raise RequestRejectedError(409, {'error': 'assist_loop_running'})

    monkeypatch.setattr(assist_service, 'require_no_live_loop', held)
    tick()
    assert runs(pg, project) == []


def test_a_failed_run_is_retried_only_after_the_backoff(pg, world) -> None:
    project = make_project(pg)
    consumer(pg)
    tick(10_000.0)
    sql(pg, "UPDATE jobs SET status = 'failed', finished_at = now() WHERE kind = 'cluster_run'")
    tick(10_100.0)  # notices the failure, waits the profile's 600 s
    tick(10_100.0 + 599)
    assert len(runs(pg, project)) == 1
    tick(10_100.0 + 600)
    assert len(runs(pg, project)) == 2


def test_a_project_with_the_clustering_stage_off_is_left_alone(pg, world) -> None:
    project = make_project(pg)
    consumer(pg)
    stages = (
        '{"detect": true, "region": true, "embed_crops": true, "embed_frame": true, "ocr": false, '
        '"near_duplicates": true, "signals": false, "clustering": false, "previews": false}'
    )
    sql(
        pg,
        "UPDATE project_settings SET processing = %s::jsonb, updated_by = 'test' WHERE project_id = %s",
        '{"preset": "custom", "stages": ' + stages + '}',
        project,
    )
    tick()
    assert runs(pg, project) == []


def test_a_clock_carried_over_from_an_older_install_names_no_job_and_costs_one_backoff(
    pg, world
) -> None:
    project = make_project(pg)
    consumer(pg)
    sql(
        pg,
        "INSERT INTO project_state (project_id, key, value) VALUES (%s, 'cluster_refresh', %s)",
        project,
        '{"last_trained_count": 120, "job_id": "al_20260101_1"}',
    )
    tick(10_000.0)
    assert runs(pg, project) == []
    tick(10_000.0 + 600)
    assert len(runs(pg, project)) == 1
