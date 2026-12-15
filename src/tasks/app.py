"""The Celery app of the API image: ``celery -A src.tasks.app worker|beat``.

Importing this module imports no task handler's heavy dependencies and opens no connection.
Every task module is in ``include=`` now, so a lane only fills its own module.
"""

from __future__ import annotations

from typing import Any

from celery.signals import beat_init, setup_logging, worker_init, worker_process_shutdown

from src.config.gpu_arbiter import reject_arbiter_on_home_footprint
from src.config.queue import TaskQueues
from src.config.retired_env import reject_retired_env
from src.tasks import beat_lock, queue_hooks, queue_liveness, worker_metrics
from src.tasks.beat_schedule import apply_schedule
from src.tasks.runtime.gpu_app import build_app, install_worker_signals
from src.tasks.runtime.log_context import install_log_context
from src.utils.metrics_processes import forget_process


TASK_MODULES = (
    'src.tasks.infra',
    'src.tasks.reaper',
    'src.tasks.jobs_a',
    'src.tasks.jobs_b',
    'src.tasks.jobs_c',
    'src.tasks.trigger',
    'src.tasks.assist_loop',
    'src.tasks.periodic',
    'src.tasks.b4_fanout',
    'src.tasks.b4_project',
    'src.tasks.beat_schedule',
    'src.tasks.clustering',
    'src.tasks.embedding_reindex',
    'src.tasks.near_dup',
    'src.tasks.source_backfill',
    'src.tasks.region_text',
    'src.tasks.record_derived',
    'src.tasks.library_video',
    'src.tasks.library_video_analyse',
    'src.tasks.library_video_tracks',
    'src.tasks.library_video_captions',
    'src.tasks.library_video_clip',
    'src.tasks.library_video_highlight',
    'src.tasks.library_video_open_vocab',
    'src.tasks.library_video_transcript',
    'src.tasks.library_scan',
    'src.tasks.library_erasure',
    'src.tasks.library_metadata',
    'src.tasks.library_people',
    'src.tasks.library_organise',
    'src.tasks.library_source_scan',
    'src.tasks.library_sidecar',
    'src.tasks.library_albums',
    'src.tasks.library_send',
    'src.tasks.library_places',
    'src.tasks.library_points',
    'src.tasks.library_events',
    'src.tasks.library_calendar',
    'src.tasks.library_render',
    'src.tasks.library_stack_rank',
    'src.tasks.library_cleanup',
    'src.tasks.library_memories',
    'src.tasks.library_exclusion',
    'src.tasks.library_graph',
    'src.tasks.library_captions',
    'src.tasks.library_meanings',
    'src.tasks.library_statistics',
    'src.tasks.library_automation',
    'src.tasks.library_zip',
    'src.tasks.library_storage_tree',
    'src.tasks.library_health',
    'src.tasks.library_path_repair',
    'src.tasks.library_understand',
    'src.tasks.backup',
    'src.tasks.library_print_export',
    'src.tasks.library_print',
    'src.tasks.phone',
    'src.tasks.privacy_redact',
    'src.tasks.share_copy',
    'src.tasks.share_people',
    'src.tasks.share_zip',
)


def configure_worker_logging(**_: Any) -> None:
    """``setup_logging``: a worker logs through the application's own setup, so the redaction of
    readings and of database detail applies to its lines as it does to the API's. Celery leaves the
    loggers alone when this signal has a receiver
    (https://docs.celeryq.dev/en/stable/userguide/signals.html#setup-logging)."""
    # Imported here: src.core pulls in the inference clients (test_no_cuda_import).
    from src.core.logging import configure_logging_from_settings

    configure_logging_from_settings()


app = build_app(TASK_MODULES)
install_worker_signals()
install_log_context()
setup_logging.connect(configure_worker_logging, dispatch_uid='op.app.setup_logging', weak=False)
queue_hooks.install()
queue_liveness.install()
worker_metrics.install()
app.on_after_configure.connect(apply_schedule, sender=app, weak=False)


SWAP_QUEUES = frozenset({TaskQueues.BACKUP, TaskQueues.PERIODIC})
"""The queues a restore's swap needs to finish: ``backup`` runs the executor, ``periodic`` the stall tick that
sends it again (beat, which sends the tick, is one of them too)."""


def _consumed_queues() -> set[str]:
    return set(app.amqp.queues.consume_from)


def _require_current_schema(*, finishes_swap: bool) -> None:
    # Imported here: importing this module must not import SQLAlchemy (test_no_cuda_import).
    from src.db import schema_check

    schema_check.require_current_schema(finishes_swap=finishes_swap)


def _require_front_settings() -> None:
    # Imported here for the same reason as above. Only the ``jobs`` queue's tasks (ingest, combine,
    # project delete) call the front; the queues are set before ``worker_init`` is sent.
    if TaskQueues.JOBS in app.amqp.queues.consume_from:
        from src.clients.photo_path import require_front_settings

        require_front_settings()


@worker_init.connect(weak=False)
def _on_worker_init(**_: Any) -> None:
    reject_retired_env()
    reject_arbiter_on_home_footprint()
    _require_current_schema(finishes_swap=not SWAP_QUEUES.isdisjoint(_consumed_queues()))
    _require_front_settings()


@beat_init.connect(weak=False)
def _on_beat_init(**_: Any) -> None:
    reject_retired_env()
    reject_arbiter_on_home_footprint()
    _require_current_schema(finishes_swap=True)


beat_init.connect(beat_lock.hold_single_beat, weak=False)


@worker_process_shutdown.connect(weak=False)
def _on_worker_process_shutdown(pid: int, **_: Any) -> None:
    """A pool child is leaving (``--max-tasks-per-child`` or a stop): drop its live-gauge files
    (the child ends with ``os._exit``, which runs no ``atexit``)."""
    forget_process(pid)
