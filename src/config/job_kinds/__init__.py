"""Every job kind, aggregated from one module per lane (so lanes never edit the same file)."""

from __future__ import annotations

from src.config.job_kinds import (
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
from src.config.job_kinds.kind import JobKind


_MODULES = (
    infra,
    backup,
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
    library_print_export,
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
    phone,
    privacy_redact,
    share_copy,
    share_people,
    share_zip,
)


def _collect() -> dict[str, JobKind]:
    kinds: dict[str, JobKind] = {}
    names: set[str] = set()
    for module in _MODULES:
        for kind in module.KINDS:
            if kind.name in kinds:
                raise ValueError(f'job kind {kind.name!r} declared twice')
            if kind.task_name in names:
                raise ValueError(f'task name {kind.task_name!r} used by two job kinds')
            kinds[kind.name] = kind
            names.add(kind.task_name)
    return kinds


KINDS: dict[str, JobKind] = _collect()
KIND_BY_TASK: dict[str, JobKind] = {kind.task_name: kind for kind in KINDS.values()}

__all__ = ['KINDS', 'KIND_BY_TASK', 'JobKind']
