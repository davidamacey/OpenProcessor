"""The beat schedule names exactly the periodic tasks, each routed to ``periodic``, limited, and
with ``expires`` equal to its interval so a backlog behind a stalled consumer is dropped.

https://docs.celeryq.dev/en/stable/userguide/periodic-tasks.html
"""

from __future__ import annotations

import pytest
from celery.schedules import crontab

from src.config.queue import TaskQueues
from src.config.task_routes import ROUTES
from src.tasks.beat_schedule import HOURLY_EXPIRES_S, build_schedule


EXPECTED = {
    'reaper',
    'ingest_dispatch',
    'open_vocab_sweep',
    'job_stats',
    'vlm_batch_staging_sweep',
    'upload_sweep',
    'direct_upload_sweep',
    'phone_upload_sweep',
    'reload_promoted',
    'serving_inventory',
    'resource_reachability',
    'cluster_refresh',
    'db_backup',
    'near_dup_rescore',
    'near_dup_full_build',
    'sum_compact',
    'sum_drift_check',
    'video_cache',
    'keyword_import',
    'library_person_assign',
    'library_trash_expire',
    'library_source_scan',
    'library_places',
    'library_events',
    'library_calendar',
    'library_memories',
    'library_meanings',
    'library_meanings_incremental',
    'library_render_sweep',
    'library_exclusion',
    'library_statistics',
    'library_zip_expire',
    'library_health',
    'library_automation',
    'project_size_reconcile',
    'region_text_vote',
    'phone_sync_prune',
    'phone_marks_reconcile',
}
EVERY_HOUR = {
    'library_memories',
    'library_meanings',
    'library_exclusion',
    'library_statistics',
    'library_zip_expire',
    'library_health',
}


@pytest.fixture(autouse=True)
def _backup_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_DB_BACKUP_INTERVAL_H', '6')


@pytest.fixture
def worker_app(queue_env):
    from src.tasks.app import app

    app.loader.import_default_modules()
    return app


def test_the_schedule_names_exactly_the_periodic_tasks() -> None:
    assert set(build_schedule()) == EXPECTED


def test_every_entry_is_a_registered_task_on_the_periodic_queue_that_expires(worker_app) -> None:
    for name, entry in build_schedule().items():
        task = worker_app.tasks[entry['task']]
        expected_queue = TaskQueues.ARBITER if name == 'gpu_arbiter' else TaskQueues.PERIODIC
        assert ROUTES[entry['task']] == expected_queue, name
        limits = (3300, 3600) if name in ('db_backup', 'sum_drift_check') else (120, 150)
        assert (task.soft_time_limit, task.time_limit) == limits, name
        expires = HOURLY_EXPIRES_S if name in EVERY_HOUR else entry['schedule']
        assert entry['options'] == {'expires': expires}, name


def test_the_app_applies_the_built_schedule(worker_app) -> None:
    # db_backup is present only when the environment asks for it at the time the app configures
    assert set(worker_app.conf.beat_schedule) - {'db_backup'} == EXPECTED - {'db_backup'}


def test_the_phone_upload_sweep_runs_daily_and_its_tick_is_registered(worker_app) -> None:
    entry = build_schedule()['phone_upload_sweep']
    assert entry['schedule'] == 24 * 60 * 60.0
    assert entry['task'] in worker_app.tasks


def test_the_compactor_tick_runs_every_five_seconds_and_the_drift_check_daily() -> None:
    schedule = build_schedule()
    assert schedule['sum_compact']['schedule'] == 5.0
    assert schedule['sum_drift_check']['schedule'] == 24 * 60 * 60.0


def test_the_ingest_dispatch_interval_is_the_env_value_and_zero_turns_it_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_INGEST_DISPATCH_S', '12')
    assert build_schedule()['ingest_dispatch']['schedule'] == 12.0
    monkeypatch.setenv('OP_INGEST_DISPATCH_S', '0')
    assert 'ingest_dispatch' not in build_schedule()


def test_the_cluster_refresh_interval_is_the_env_value_and_zero_turns_it_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert build_schedule()['cluster_refresh']['schedule'] == 120.0
    monkeypatch.setenv('OP_CLUSTER_REFRESH_INTERVAL_S', '45')
    assert build_schedule()['cluster_refresh']['schedule'] == 45.0
    monkeypatch.setenv('OP_CLUSTER_REFRESH_INTERVAL_S', '0')
    assert 'cluster_refresh' not in build_schedule()


def test_the_database_backup_is_scheduled_only_when_its_interval_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert build_schedule()['db_backup']['schedule'] == 6 * 3600.0
    monkeypatch.delenv('OP_DB_BACKUP_INTERVAL_H')
    assert 'db_backup' not in build_schedule()


def test_the_library_ticks_run_every_hour_and_each_job_waits_for_its_local_hour() -> None:
    schedule = build_schedule()
    assert schedule['library_meanings']['schedule'] == crontab(minute=30)
    assert schedule['library_exclusion']['schedule'] == crontab(minute=0)
    assert schedule['library_memories']['schedule'] == crontab(minute=0)
    for name in ('library_meanings', 'library_exclusion', 'library_memories'):
        assert schedule[name]['task'] == f'op.periodic.{name}'


def test_the_incremental_meanings_tick_runs_every_slot_of_the_job_key() -> None:
    from src.services.periodic.library_meanings import INCREMENTAL_SLOT_S

    entry = build_schedule()['library_meanings_incremental']
    assert entry['schedule'] == float(INCREMENTAL_SLOT_S)
    assert entry['task'] == 'op.periodic.library_meanings_incremental'
