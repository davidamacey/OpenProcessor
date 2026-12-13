"""The one task-name -> queue table, aggregated from one module per lane.

A decorator never passes ``queue=``: Celery merges the route under the task's own options,
so a decorator queue would silently override this table.
"""

from __future__ import annotations

from src.config.task_routes import (
    b2_embedding,
    b4_fanout,
    b4_project,
    backup,
    clustering,
    families_a,
    families_b,
    families_c,
    gpu_eval,
    gpu_export,
    gpu_train,
    infra,
    library_albums,
    library_automation,
    library_calendar,
    library_cleanup,
    library_erasure,
    library_events,
    library_exclusion,
    library_health,
    library_meanings,
    library_memories,
    library_metadata,
    library_organise,
    library_path_repair,
    library_people,
    library_places,
    library_points,
    library_print,
    library_print_export,
    library_render,
    library_scan,
    library_send,
    library_sidecar,
    library_source_scan,
    library_stack_rank,
    library_statistics,
    library_storage_tree,
    library_understand,
    library_video,
    library_video_analyse,
    library_video_captions,
    library_video_clip,
    library_video_highlight,
    library_video_tracks,
    library_video_transcript,
    library_zip,
    near_dup,
    periodic,
    phone,
    privacy_redact,
    promote,
    record_derived,
    region_text,
    share_copy,
    share_people,
    share_zip,
    source_backfill,
    trigger,
)


_MODULES = (
    infra,
    backup,
    periodic,
    families_a,
    families_b,
    families_c,
    trigger,
    gpu_train,
    gpu_export,
    gpu_eval,
    promote,
    b4_fanout,
    b4_project,
    clustering,
    b2_embedding,
    near_dup,
    source_backfill,
    region_text,
    record_derived,
    library_erasure,
    library_video,
    library_video_analyse,
    library_video_tracks,
    library_video_captions,
    library_video_clip,
    library_video_highlight,
    library_video_transcript,
    library_scan,
    library_metadata,
    library_people,
    library_organise,
    library_source_scan,
    library_sidecar,
    library_albums,
    library_send,
    library_places,
    library_points,
    library_print,
    library_events,
    library_calendar,
    library_render,
    library_stack_rank,
    library_cleanup,
    library_memories,
    library_exclusion,
    library_meanings,
    library_statistics,
    library_zip,
    library_storage_tree,
    library_health,
    library_path_repair,
    library_automation,
    library_understand,
    library_print_export,
    phone,
    privacy_redact,
    share_copy,
    share_people,
    share_zip,
)


def _collect() -> dict[str, str]:
    routes: dict[str, str] = {}
    for module in _MODULES:
        for task_name, queue in module.ROUTES.items():
            if task_name in routes:
                raise ValueError(f'task {task_name!r} routed twice')
            routes[task_name] = queue
    return routes


ROUTES: dict[str, str] = _collect()
NON_JOB_TASKS: frozenset[str] = backup.NON_JOB_TASKS
"""Tasks on a job queue that have no job kind on purpose (each module says why)."""


def celery_task_routes() -> dict[str, dict[str, str]]:
    """The ``task_routes`` setting."""
    return {name: {'queue': queue} for name, queue in ROUTES.items()}


__all__ = ['NON_JOB_TASKS', 'ROUTES', 'celery_task_routes']
