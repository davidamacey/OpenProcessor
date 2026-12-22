"""The beat schedule names exactly the periodic tasks, each routed to ``periodic``, limited, and
with ``expires`` equal to its interval so a backlog behind a stalled consumer is dropped.

https://docs.celeryq.dev/en/stable/userguide/periodic-tasks.html
"""

from __future__ import annotations

import pytest
from celery.schedules import crontab

from src.config.job_kinds import KINDS
from src.config.queue import TaskQueues
from src.config.task_routes import ROUTES
from src.tasks.beat_schedule import HOURLY_EXPIRES_S, build_schedule


EXPECTED = {
    'reaper',
    'backup_maintenance',
    'ingest_dispatch',
    'open_vocab_sweep',
    'embedding_backfill',
    'plate_text_purge',
    'plate_text_retention',
    'outbound_sweep',
    'job_stats',
    'upload_sweep',
    'direct_upload_sweep',
    'phone_upload_sweep',
    'phone_upload_drain',
    'reload_promoted',
    'serving_inventory',
    'resource_reachability',
    'cluster_refresh',
    'backup',
    'near_dup_rescore',
    'near_dup_full_build',
    'sum_compact',
    'sum_drift_check',
    'video_cache',
    'video_dispatch',
    'video_prepare',
    'video_transcript',
    'video_transcript_refresh',
    'keyword_import',
    'library_person_assign',
    'library_trash_expire',
    'library_source_scan',
    'library_places',
    'library_events',
    'library_calendar',
    'library_memories',
    'library_graph',
    'library_captions',
    'library_meanings',
    'library_meanings_incremental',
    'library_render_sweep',
    'library_print_sweep',
    'library_exclusion',
    'library_statistics',
    'library_zip_expire',
    'library_health',
    'library_automation',
    'project_size_reconcile',
    'project_delete_sweep',
    'region_text_vote',
    'staged_analysis',
    'phone_sync_prune',
    'phone_marks_reconcile',
    'accounts_prune',
    'accounts_delete',
    'share_notify',
    'share_sweep',
}
EVERY_HOUR = {
    'library_memories',
    'library_graph',
    'library_captions',
    'library_meanings',
    'library_exclusion',
    'library_statistics',
    'library_zip_expire',
    'library_health',
    'share_sweep',
    'plate_text_retention',
    'outbound_sweep',
    'video_transcript_refresh',
}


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
        limits = (3300, 3600) if name == 'sum_drift_check' else (120, 150)
        assert (task.soft_time_limit, task.time_limit) == limits, name
        expires = HOURLY_EXPIRES_S if name in EVERY_HOUR else entry['schedule']
        assert entry['options'] == {'expires': expires}, name


def test_the_app_applies_the_built_schedule(worker_app) -> None:
    assert set(worker_app.conf.beat_schedule) == EXPECTED


def test_the_embedding_backfill_tick_runs_every_ten_minutes_and_can_be_turned_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert build_schedule()['embedding_backfill']['schedule'] == 600.0
    monkeypatch.setenv('OP_EMBEDDING_BACKFILL_S', '0')
    assert 'embedding_backfill' not in build_schedule()


def test_the_plate_text_purge_tick_runs_every_ten_minutes() -> None:
    assert build_schedule()['plate_text_purge']['schedule'] == 600.0


def test_the_plate_text_retention_tick_runs_daily_at_night() -> None:
    entry = build_schedule()['plate_text_retention']
    assert entry['schedule'] == crontab(hour=2, minute=50)
    assert entry['task'] == 'op.periodic.plate_text_retention'


def test_the_video_prepare_tick_runs_every_ten_minutes() -> None:
    assert build_schedule()['video_prepare']['schedule'] == 600.0


def test_the_library_backup_tick_runs_every_ten_minutes() -> None:
    assert build_schedule()['backup']['schedule'] == 600.0


def test_the_restore_stall_tick_runs_every_minute() -> None:
    assert build_schedule()['backup_maintenance']['schedule'] == 60.0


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


def test_the_library_ticks_run_every_hour_and_each_job_waits_for_its_local_hour() -> None:
    schedule = build_schedule()
    assert schedule['library_meanings']['schedule'] == crontab(minute=30)
    assert schedule['library_exclusion']['schedule'] == crontab(minute=0)
    assert schedule['library_memories']['schedule'] == crontab(minute=0)
    assert schedule['library_graph']['schedule'] == crontab(minute=10)
    assert schedule['library_captions']['schedule'] == crontab(minute=25)
    assert schedule['library_captions']['task'] == 'op.periodic.library_captions'
    for name in ('library_meanings', 'library_exclusion', 'library_memories', 'library_graph'):
        assert schedule[name]['task'] == f'op.periodic.{name}'


@pytest.mark.parametrize(
    'kind',
    [
        'library_meanings_build',
        'library_graph_build',
        'library_memories_build',
        'library_statistics',
        'library_exclusion_sweep',
    ],
)
def test_a_nightly_job_waits_a_day_in_the_queue(kind: str) -> None:
    """Its idempotency key carries the day, so a job that failed waiting is not started again."""
    assert KINDS[kind].max_queue_wait_s == 24 * 3600


def test_the_incremental_meanings_tick_runs_every_slot_of_the_job_key() -> None:
    from src.services.periodic.library_meanings import INCREMENTAL_SLOT_S

    entry = build_schedule()['library_meanings_incremental']
    assert entry['schedule'] == float(INCREMENTAL_SLOT_S)
    assert entry['task'] == 'op.periodic.library_meanings_incremental'


def test_the_transcript_sweep_ticks_every_two_minutes_and_once_a_day_at_twenty_to_four() -> None:
    schedule = build_schedule()
    assert schedule['video_transcript']['schedule'] == 120.0
    assert schedule['video_transcript']['task'] == 'op.periodic.video_transcript'
    assert schedule['video_transcript_refresh']['schedule'] == crontab(hour=3, minute=40)
    assert schedule['video_transcript_refresh']['task'] == 'op.periodic.video_transcript_refresh'


def _home(monkeypatch: pytest.MonkeyPatch, footprint: str, on_demand: str = 'true') -> None:
    monkeypatch.setenv('OP_FOOTPRINT', footprint)
    monkeypatch.setenv('OP_MODEL_ON_DEMAND', on_demand)
    monkeypatch.delenv('OP_GPU_ARBITER_CONTAINERS', raising=False)


@pytest.mark.parametrize('footprint', ['tiny', 'small'])
def test_a_home_footprint_runs_the_claim_tick_at_the_arbiters_pace(
    monkeypatch: pytest.MonkeyPatch, footprint: str
) -> None:
    _home(monkeypatch, footprint)
    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '0')  # claims are served even with no idle clock
    entry = build_schedule()['model_idle_unload']
    assert entry['schedule'] == 15.0
    assert entry['options'] == {'expires': 15.0}
    assert 'gpu_arbiter' not in build_schedule()


def test_the_idle_tick_keeps_its_minute_off_the_home_footprints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _home(monkeypatch, 'standard')
    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '300')
    assert build_schedule()['model_idle_unload']['schedule'] == 60.0
    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '0')
    assert 'model_idle_unload' not in build_schedule()


def test_a_home_footprint_that_does_not_load_on_demand_has_no_claim_tick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _home(monkeypatch, 'tiny', on_demand='false')
    assert 'model_idle_unload' not in build_schedule()
