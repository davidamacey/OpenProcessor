"""The beat schedule: every periodic task with its interval (02b section 4.1).

Each entry carries ``expires`` equal to its interval, so a backlog behind a stalled consumer is
dropped instead of replayed (Celery periodic tasks guide). ``src/tasks/app.py`` applies the
schedule when the app's configuration loads, never at import. An interval that an operator can set
(``OP_INGEST_DISPATCH_S`` and the like) is read when the schedule is built; ``0`` leaves the entry
out. ``gpu_arbiter`` is present only when ``OP_GPU_ARBITER_CONTAINERS`` is set, and ``model_idle_unload`` only when
``OP_MODEL_ON_DEMAND`` is true and ``OP_MODEL_IDLE_UNLOAD_S`` is above 0, or the home GPU sequencer is on (a home
footprint that loads on demand): the same tick serves the GPU claims, so it runs at the arbiter's 15 s then.
"""

from __future__ import annotations

from typing import Any

from celery.schedules import crontab

from src.clients import model_residency
from src.config.cluster_profile import DEFAULT_REFRESH_INTERVAL_S, REFRESH_INTERVAL_ENV
from src.config.env import env_float, env_int, env_str
from src.config.footprint import sequencer_enabled
from src.domain.phone_processing import DRAIN_TICK_S


REAPER_DEFAULT_S = 30
REAPER_INTERVAL_S = env_int('OP_REAPER_INTERVAL_S', REAPER_DEFAULT_S, minimum=1)
INGEST_DISPATCH_DEFAULT_S = 5.0
OPEN_VOCAB_SWEEP_DEFAULT_S = 120
EMBEDDING_BACKFILL_ENV = 'OP_EMBEDDING_BACKFILL_S'
EMBEDDING_BACKFILL_DEFAULT_S = 10 * 60
"""As the keyword import and the render sweep: a hole in a second space only delays that space's search, and the read
that finds none is one key-ordered walk, so ten minutes keeps the cost low and the lag short."""
JOB_STATS_INTERVAL_S = 30
UPLOAD_SWEEP_INTERVAL_S = 60 * 60
DIRECT_UPLOAD_SWEEP_INTERVAL_S = 60 * 60
PHONE_UPLOAD_SWEEP_INTERVAL_S = 24 * 60 * 60
PHONE_UPLOAD_DRAIN_INTERVAL_S = DRAIN_TICK_S
NEAR_DUP_RESCORE_INTERVAL_S = 30
RELOAD_PROMOTED_INTERVAL_S = 15
MODEL_IDLE_UNLOAD_INTERVAL_S = 60
SERVING_INVENTORY_INTERVAL_S = 60
NEAR_DUP_FULL_BUILD_INTERVAL_S = 7 * 24 * 60 * 60
GPU_ARBITER_INTERVAL_S = 15
HOME_SEQUENCER_INTERVAL_S = GPU_ARBITER_INTERVAL_S
"""A GPU job waits for the sequencer's confirmation, so the pass runs as often as the arbiter's does."""
RESOURCE_REACHABILITY_INTERVAL_S = 30
SUM_COMPACT_INTERVAL_S = 5
SUM_DRIFT_CHECK_INTERVAL_S = 24 * 60 * 60
ACCOUNTS_PRUNE_INTERVAL_S = 24 * 60 * 60
ACCOUNTS_DELETE_INTERVAL_S = 24 * 60 * 60
SHARE_NOTIFY_INTERVAL_S = 60
VIDEO_CACHE_INTERVAL_S = 10 * 60
VIDEO_DISPATCH_INTERVAL_S = 60
VIDEO_PREPARE_INTERVAL_S = 10 * 60
VIDEO_TRANSCRIPT_INTERVAL_S = 120
KEYWORD_IMPORT_INTERVAL_S = 10 * 60
LIBRARY_TRASH_EXPIRE_INTERVAL_S = 24 * 60 * 60
LIBRARY_SOURCE_SCAN_INTERVAL_S = 60 * 60
LIBRARY_RENDER_SWEEP_INTERVAL_S = 10 * 60
LIBRARY_PRINT_SWEEP_INTERVAL_S = 10 * 60
LIBRARY_MEANINGS_INCREMENTAL_INTERVAL_S = 10 * 60
"""Equal to ``library_meanings.INCREMENTAL_SLOT_S`` (a test holds them equal; the beat does not import
the service stack)."""
PROJECT_SIZE_RECONCILE_INTERVAL_S = 6 * 60 * 60
PROJECT_DELETE_SWEEP_INTERVAL_S = 60
OUTBOUND_SWEEP_AT = (4, 10)
"""The daily sweep of the burned copies of what leaves the account runs at this hour and minute (server time)."""
REGION_TEXT_VOTE_INTERVAL_S = 60
PLATE_TEXT_PURGE_INTERVAL_S = 10 * 60
"""A flip of the deployment ceiling to ``off`` has no request, so the purge of a library follows within this
interval; the read per library is three index-led existence probes, only for a library that is ``off``."""
STAGED_ANALYSIS_INTERVAL_S = 10 * 60
LIBRARY_MEMORIES_MINUTE = 0
LIBRARY_MEANINGS_MINUTE = 30
LIBRARY_GRAPH_MINUTE = 10
LIBRARY_CAPTIONS_MINUTE = 25
LIBRARY_EXCLUSION_MINUTE = 0
LIBRARY_STATISTICS_MINUTE = 15
LIBRARY_AUTOMATION_INTERVAL_S = 300
LIBRARY_ZIP_EXPIRE_MINUTE = 45
SHARE_SWEEP_MINUTE = 20
LIBRARY_HEALTH_MINUTE = 45
VIDEO_TRANSCRIPT_REFRESH_AT = (3, 40)
PLATE_TEXT_RETENTION_AT = (2, 50)
"""The daily sweep that reads transcripts again runs at this hour and minute (server time)."""
"""The three library ticks run every hour at these minutes. Each tick starts a library's job once its
local hour has been reached (meanings 1, exclusion check 2, memories build 3), so the meanings and the
exclusion check come before the memories build, which reads their results, in every time zone."""
HOURLY_EXPIRES_S = 60 * 60
BACKUP_TICK_S = 10 * 60
BACKUP_MAINTENANCE_TICK_S = 60
"""The restore's stall tick: a stalled executor is sent again within a minute of ``EXECUTOR_STALL_S``."""
PHONE_SYNC_PRUNE_INTERVAL_S = 24 * 60 * 60
PHONE_MARKS_RECONCILE_INTERVAL_S = 24 * 60 * 60


def _every(task: str, seconds: float) -> dict[str, Any]:
    return {'task': task, 'schedule': float(seconds), 'options': {'expires': seconds}}


def _hourly_at(task: str, minute: int) -> dict[str, Any]:
    """A task at ``minute`` past every hour (Celery's ``crontab``, periodic tasks guide). A message that
    waits longer than :data:`HOURLY_EXPIRES_S` for a consumer is dropped: the next hour's tick takes
    its place."""
    return {
        'task': task,
        'schedule': crontab(minute=minute),
        'options': {'expires': HOURLY_EXPIRES_S},
    }


def _daily_at(task: str, hour: int, minute: int) -> dict[str, Any]:
    """A task once a day at ``hour``:``minute`` (Celery's ``crontab``); dropped like an hourly one when no consumer
    takes it within :data:`HOURLY_EXPIRES_S`."""
    return {
        'task': task,
        'schedule': crontab(hour=hour, minute=minute),
        'options': {'expires': HOURLY_EXPIRES_S},
    }


def build_schedule() -> dict[str, dict[str, Any]]:
    schedule = {'reaper': _every('op.periodic.reaper', REAPER_INTERVAL_S)}
    ingest = env_float('OP_INGEST_DISPATCH_S', INGEST_DISPATCH_DEFAULT_S, minimum=0.0)
    if ingest > 0:
        schedule['ingest_dispatch'] = _every('op.periodic.ingest_dispatch', ingest)
    sweep = env_int('OP_OPEN_VOCAB_SWEEP_S', OPEN_VOCAB_SWEEP_DEFAULT_S, minimum=0)
    if sweep > 0:
        schedule['open_vocab_sweep'] = _every('op.periodic.open_vocab_sweep', sweep)
    backfill = env_int(EMBEDDING_BACKFILL_ENV, EMBEDDING_BACKFILL_DEFAULT_S, minimum=0)
    if backfill > 0:
        schedule['embedding_backfill'] = _every('op.periodic.embedding_backfill', backfill)
    schedule['job_stats'] = _every('op.periodic.job_stats', JOB_STATS_INTERVAL_S)
    schedule['upload_sweep'] = _every('op.periodic.upload_sweep', UPLOAD_SWEEP_INTERVAL_S)
    schedule['direct_upload_sweep'] = _every(
        'op.periodic.direct_upload_sweep', DIRECT_UPLOAD_SWEEP_INTERVAL_S
    )
    schedule['phone_upload_sweep'] = _every(
        'op.periodic.phone_upload_sweep', PHONE_UPLOAD_SWEEP_INTERVAL_S
    )
    schedule['phone_upload_drain'] = _every(
        'op.periodic.phone_upload_drain', PHONE_UPLOAD_DRAIN_INTERVAL_S
    )
    schedule['serving_inventory'] = _every(
        'op.periodic.serving_inventory', SERVING_INVENTORY_INTERVAL_S
    )
    schedule['reload_promoted'] = _every('op.periodic.reload_promoted', RELOAD_PROMOTED_INTERVAL_S)
    if sequencer_enabled():
        schedule['model_idle_unload'] = _every(
            'op.periodic.model_idle_unload', HOME_SEQUENCER_INTERVAL_S
        )
    elif model_residency.on_demand() and model_residency.idle_unload_s() > 0:
        schedule['model_idle_unload'] = _every(
            'op.periodic.model_idle_unload', MODEL_IDLE_UNLOAD_INTERVAL_S
        )
    schedule['resource_reachability'] = _every(
        'op.periodic.resource_reachability', RESOURCE_REACHABILITY_INTERVAL_S
    )
    refresh = env_int(REFRESH_INTERVAL_ENV, DEFAULT_REFRESH_INTERVAL_S, minimum=0)
    if refresh > 0:
        schedule['cluster_refresh'] = _every('op.periodic.cluster_refresh', refresh)
    schedule['backup'] = _every('op.periodic.backup', BACKUP_TICK_S)
    schedule['backup_maintenance'] = _every(
        'op.periodic.backup_maintenance', BACKUP_MAINTENANCE_TICK_S
    )
    if env_str('OP_GPU_ARBITER_CONTAINERS').strip():
        # Only with the overlay: ``expires`` is checked by the worker that receives the message,
        # so a queue with no consumer (``arbiter`` without gpu-arbiter-worker) would pile up.
        schedule['gpu_arbiter'] = _every('op.periodic.gpu_arbiter', GPU_ARBITER_INTERVAL_S)
    schedule['near_dup_rescore'] = _every(
        'op.periodic.near_dup_rescore', NEAR_DUP_RESCORE_INTERVAL_S
    )
    schedule['near_dup_full_build'] = _every(
        'op.periodic.near_dup_full_build', NEAR_DUP_FULL_BUILD_INTERVAL_S
    )
    schedule['sum_compact'] = _every('op.periodic.sum_compact', SUM_COMPACT_INTERVAL_S)
    schedule['sum_drift_check'] = _every('op.periodic.sum_drift_check', SUM_DRIFT_CHECK_INTERVAL_S)
    schedule['video_cache'] = _every('op.periodic.video_cache', VIDEO_CACHE_INTERVAL_S)
    schedule['video_dispatch'] = _every('op.periodic.video_dispatch', VIDEO_DISPATCH_INTERVAL_S)
    schedule['video_prepare'] = _every('op.periodic.video_prepare', VIDEO_PREPARE_INTERVAL_S)
    schedule['video_transcript'] = _every(
        'op.periodic.video_transcript', VIDEO_TRANSCRIPT_INTERVAL_S
    )
    schedule['video_transcript_refresh'] = _daily_at(
        'op.periodic.video_transcript_refresh', *VIDEO_TRANSCRIPT_REFRESH_AT
    )
    schedule['keyword_import'] = _every('op.periodic.keyword_import', KEYWORD_IMPORT_INTERVAL_S)
    schedule['library_person_assign'] = _every('op.periodic.library_person_assign', 15)
    schedule['library_trash_expire'] = _every(
        'op.periodic.library_trash_expire', LIBRARY_TRASH_EXPIRE_INTERVAL_S
    )
    schedule['library_source_scan'] = _every(
        'op.periodic.library_source_scan', LIBRARY_SOURCE_SCAN_INTERVAL_S
    )
    schedule['library_places'] = _every('op.periodic.library_places', 30)
    schedule['library_events'] = _every('op.periodic.library_events', 300)
    schedule['library_calendar'] = _every('op.periodic.library_calendar', 900)
    schedule['library_render_sweep'] = _every(
        'op.periodic.library_render_sweep', LIBRARY_RENDER_SWEEP_INTERVAL_S
    )
    schedule['staged_analysis'] = _every('op.periodic.staged_analysis', STAGED_ANALYSIS_INTERVAL_S)
    schedule['library_print_sweep'] = _every(
        'op.periodic.library_print_sweep', LIBRARY_PRINT_SWEEP_INTERVAL_S
    )
    schedule['library_meanings'] = _hourly_at(
        'op.periodic.library_meanings', LIBRARY_MEANINGS_MINUTE
    )
    schedule['library_meanings_incremental'] = _every(
        'op.periodic.library_meanings_incremental', LIBRARY_MEANINGS_INCREMENTAL_INTERVAL_S
    )
    schedule['library_graph'] = _hourly_at('op.periodic.library_graph', LIBRARY_GRAPH_MINUTE)
    schedule['library_captions'] = _hourly_at(
        'op.periodic.library_captions', LIBRARY_CAPTIONS_MINUTE
    )
    schedule['library_memories'] = _hourly_at(
        'op.periodic.library_memories', LIBRARY_MEMORIES_MINUTE
    )
    schedule['library_exclusion'] = _hourly_at(
        'op.periodic.library_exclusion', LIBRARY_EXCLUSION_MINUTE
    )
    schedule['library_statistics'] = _hourly_at(
        'op.periodic.library_statistics', LIBRARY_STATISTICS_MINUTE
    )
    schedule['library_zip_expire'] = _hourly_at(
        'op.periodic.library_zip_expire', LIBRARY_ZIP_EXPIRE_MINUTE
    )
    schedule['library_health'] = _hourly_at('op.periodic.library_health', LIBRARY_HEALTH_MINUTE)
    schedule['library_automation'] = _every(
        'op.periodic.library_automation', LIBRARY_AUTOMATION_INTERVAL_S
    )
    schedule['project_size_reconcile'] = _every(
        'op.periodic.project_size_reconcile', PROJECT_SIZE_RECONCILE_INTERVAL_S
    )
    schedule['project_delete_sweep'] = _every(
        'op.periodic.project_delete_sweep', PROJECT_DELETE_SWEEP_INTERVAL_S
    )
    schedule['region_text_vote'] = _every(
        'op.periodic.region_text_vote', REGION_TEXT_VOTE_INTERVAL_S
    )
    schedule['plate_text_purge'] = _every(
        'op.periodic.plate_text_purge', PLATE_TEXT_PURGE_INTERVAL_S
    )
    schedule['plate_text_retention'] = _daily_at(
        'op.periodic.plate_text_retention', *PLATE_TEXT_RETENTION_AT
    )
    schedule['outbound_sweep'] = _daily_at('op.periodic.outbound_sweep', *OUTBOUND_SWEEP_AT)
    schedule['phone_sync_prune'] = _every(
        'op.periodic.phone_sync_prune', PHONE_SYNC_PRUNE_INTERVAL_S
    )
    schedule['phone_marks_reconcile'] = _every(
        'op.periodic.phone_marks_reconcile', PHONE_MARKS_RECONCILE_INTERVAL_S
    )
    schedule['accounts_prune'] = _every('op.periodic.accounts_prune', ACCOUNTS_PRUNE_INTERVAL_S)
    schedule['accounts_delete'] = _every('op.periodic.accounts_delete', ACCOUNTS_DELETE_INTERVAL_S)
    schedule['share_notify'] = _every('op.periodic.share_notify', SHARE_NOTIFY_INTERVAL_S)
    schedule['share_sweep'] = _hourly_at('op.periodic.share_sweep', SHARE_SWEEP_MINUTE)
    return schedule


def apply_schedule(source: Any, **_: Any) -> None:
    """``on_after_configure`` receiver: put the schedule into the loading configuration."""
    source['beat_schedule'] = build_schedule()
