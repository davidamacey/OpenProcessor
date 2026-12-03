"""Task routes of the `periodic` family: beat ticks, on queue `periodic`."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.periodic.reaper': TaskQueues.PERIODIC,
    'op.periodic.ingest_dispatch': TaskQueues.PERIODIC,
    'op.periodic.open_vocab_sweep': TaskQueues.PERIODIC,
    'op.periodic.upload_sweep': TaskQueues.PERIODIC,
    'op.periodic.direct_upload_sweep': TaskQueues.PERIODIC,
    'op.periodic.phone_upload_sweep': TaskQueues.PERIODIC,
    'op.periodic.job_stats': TaskQueues.PERIODIC,
    'op.periodic.reload_promoted': TaskQueues.PERIODIC,
    'op.periodic.serving_inventory': TaskQueues.PERIODIC,
    'op.periodic.resource_reachability': TaskQueues.PERIODIC,
    'op.periodic.cluster_refresh': TaskQueues.PERIODIC,
    'op.periodic.backup': TaskQueues.PERIODIC,
    # The one tick that runs in the process holding the Docker socket (gpu-arbiter-worker).
    'op.periodic.gpu_arbiter': TaskQueues.ARBITER,
    'op.periodic.near_dup_rescore': TaskQueues.PERIODIC,
    'op.periodic.near_dup_full_build': TaskQueues.PERIODIC,
    'op.periodic.sum_compact': TaskQueues.PERIODIC,
    'op.periodic.sum_drift_check': TaskQueues.PERIODIC,
    'op.periodic.video_cache': TaskQueues.PERIODIC,
    'op.periodic.video_dispatch': TaskQueues.PERIODIC,
    'op.periodic.video_transcript': TaskQueues.PERIODIC,
    'op.periodic.video_transcript_refresh': TaskQueues.PERIODIC,
    'op.periodic.keyword_import': TaskQueues.PERIODIC,
    'op.periodic.library_person_assign': TaskQueues.PERIODIC,
    'op.periodic.library_trash_expire': TaskQueues.PERIODIC,
    'op.periodic.library_source_scan': TaskQueues.PERIODIC,
    'op.periodic.library_places': TaskQueues.PERIODIC,
    'op.periodic.library_events': TaskQueues.PERIODIC,
    'op.periodic.library_memories': TaskQueues.PERIODIC,
    'op.periodic.library_meanings': TaskQueues.PERIODIC,
    'op.periodic.library_meanings_incremental': TaskQueues.PERIODIC,
    'op.periodic.library_calendar': TaskQueues.PERIODIC,
    'op.periodic.library_render_sweep': TaskQueues.PERIODIC,
    'op.periodic.library_print_sweep': TaskQueues.PERIODIC,
    'op.periodic.library_exclusion': TaskQueues.PERIODIC,
    'op.periodic.library_statistics': TaskQueues.PERIODIC,
    'op.periodic.library_zip_expire': TaskQueues.PERIODIC,
    'op.periodic.library_health': TaskQueues.PERIODIC,
    'op.periodic.library_automation': TaskQueues.PERIODIC,
    'op.periodic.project_size_reconcile': TaskQueues.PERIODIC,
    'op.periodic.region_text_vote': TaskQueues.PERIODIC,
    'op.periodic.phone_sync_prune': TaskQueues.PERIODIC,
    'op.periodic.phone_marks_reconcile': TaskQueues.PERIODIC,
    'op.periodic.accounts_prune': TaskQueues.PERIODIC,
    'op.periodic.accounts_delete': TaskQueues.PERIODIC,
}
