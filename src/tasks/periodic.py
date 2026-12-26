"""The beat ticks (``op.periodic.*``), each a plain idempotent task on queue ``periodic``.

The bodies live in ``src/services/periodic/``; a task only starts one and returns. The limits are
the same for every tick (``soft_time_limit=120``, ``time_limit=150``): a tick is short work, and a
slow one is killed rather than overlapping the next.
"""

from __future__ import annotations

from src.services.periodic import (
    accounts as accounts_delete,
    accounts_prune,
    backup,
    class_rename_repair,
    cluster_refresh,
    direct_upload_sweep,
    embedding_backfill,
    gpu_arbiter,
    ingest_dispatch,
    job_stats,
    keyword_import,
    library_automation,
    library_calendar,
    library_captions,
    library_events,
    library_exclusion,
    library_graph,
    library_health,
    library_meanings,
    library_memories,
    library_person_assign,
    library_places,
    library_print,
    library_render,
    library_source_scan,
    library_statistics,
    library_trash,
    library_zip_expire,
    model_idle_unload,
    near_dup_ticks,
    open_vocab_sweep,
    outbound_tick,
    phone_upload_drain,
    phone_upload_sweep,
    plate_text_purge,
    plate_text_retention,
    project_delete_sweep,
    project_size_reconcile,
    region_text_vote,
    reload_promoted,
    resource_reachability,
    serving_inventory,
    share_notify,
    share_sweep,
    staged_analysis,
    sum_compact,
    upload_sweep,
    video_cache,
    video_dispatch,
    video_prepare,
    video_transcript,
)
from src.services.periodic.runner import run_periodic
from src.services.phone import prune as phone_prune, reconcile as phone_reconcile
from src.tasks.app import app


_TICK = {'shared': False, 'soft_time_limit': 120, 'time_limit': 150, 'ignore_result': True}


@app.task(name='op.periodic.ingest_dispatch', **_TICK)
def ingest_dispatch_tick() -> None:
    """Start the poll, scan and drain jobs that are due, for every active project."""
    run_periodic('ingest_dispatch', ingest_dispatch.tick())


@app.task(name='op.periodic.class_rename_repair', **_TICK)
def class_rename_repair_tick() -> None:
    """Finish the repair of old class renames and queue the rebuilds it still waits for."""
    run_periodic('class_rename_repair', class_rename_repair.tick())


@app.task(name='op.periodic.open_vocab_sweep', **_TICK)
def open_vocab_sweep_tick() -> None:
    """Start the next open-vocabulary drain of each project that left images pending."""
    run_periodic('open_vocab_sweep', open_vocab_sweep.tick())


@app.task(name='op.periodic.embedding_backfill', **_TICK)
def embedding_backfill_tick() -> None:
    """Start the backfill of each ready space that is not primary and has photos, boxes or objects without a vector."""
    run_periodic('embedding_backfill', embedding_backfill.tick())


@app.task(name='op.periodic.upload_sweep', **_TICK)
def upload_sweep_tick() -> None:
    """Remove extracted dataset uploads past their time that no import refers to."""
    run_periodic('upload_sweep', upload_sweep.tick())


@app.task(name='op.periodic.direct_upload_sweep', **_TICK)
def direct_upload_sweep_tick() -> None:
    """Remove direct-upload objects and open multipart uploads a day old that were never finished."""
    run_periodic('direct_upload_sweep', direct_upload_sweep.tick())


@app.task(name='op.periodic.phone_upload_sweep', **_TICK)
def phone_upload_sweep_tick() -> None:
    """Remove the files of phone uploads nobody has touched for the expiry."""
    run_periodic('phone_upload_sweep', phone_upload_sweep.tick())


@app.task(name='op.periodic.phone_upload_drain', **_TICK)
def phone_upload_drain_tick() -> None:
    """Start the drain of a library's phone uploads that the hook's own start missed or that were held up."""
    run_periodic('phone_upload_drain', phone_upload_drain.tick())


@app.task(name='op.periodic.job_stats', **_TICK)
def job_stats_tick() -> None:
    """Set the queue and job gauges from the database."""
    run_periodic('job_stats', job_stats.tick())


@app.task(name='op.periodic.near_dup_rescore', **_TICK)
def near_dup_rescore_tick() -> None:
    """Start the incremental near-duplicate rescore of each level with pending members."""
    run_periodic('near_dup_rescore', near_dup_ticks.rescore_tick())


@app.task(name='op.periodic.near_dup_full_build', **_TICK)
def near_dup_full_build_tick() -> None:
    """Start the weekly full near-duplicate build that bounds incremental drift."""
    run_periodic('near_dup_full_build', near_dup_ticks.full_build_tick())


@app.task(name='op.periodic.serving_inventory', **_TICK)
def serving_inventory_tick() -> None:
    """Record what each frame engine of the active serving profile reports."""
    run_periodic('serving_inventory', serving_inventory.tick())


@app.task(name='op.periodic.reload_promoted', **_TICK)
def reload_promoted_tick() -> None:
    """Re-load promoted models that frame engine lost in a restart."""
    run_periodic('reload_promoted', reload_promoted.tick())


@app.task(name='op.periodic.model_idle_unload', **_TICK)
def model_idle_unload_tick() -> None:
    """Unload the base models of the frame engine that have been idle past the limit."""
    run_periodic('model_idle_unload', model_idle_unload.tick())


@app.task(name='op.periodic.resource_reachability', **_TICK)
def resource_reachability_tick() -> None:
    """Probe the monitoring services and publish the answer the API serves."""
    run_periodic('resource_reachability', resource_reachability.tick())


@app.task(name='op.periodic.cluster_refresh', **_TICK)
def cluster_refresh_tick() -> None:
    """Start a cluster run for each project whose item pool grew past its profile's rule."""
    run_periodic('cluster_refresh', cluster_refresh.tick())


@app.task(name='op.periodic.backup', **_TICK)
def backup_tick() -> None:
    """Start the library backups that are due and the check and prune that follow a finished one."""
    run_periodic('backup', backup.tick())


@app.task(name='op.periodic.gpu_arbiter', **_TICK)
def gpu_arbiter_tick() -> None:
    """Stop the GPU-resident services the running claims need and start the ones they freed."""
    run_periodic('gpu_arbiter', gpu_arbiter.tick())


@app.task(name='op.periodic.sum_compact', **_TICK)
def sum_compact_tick() -> None:
    """Start the summary compactor of each project that has pending deltas."""
    run_periodic('sum_compact', sum_compact.compact_tick())


@app.task(name='op.periodic.sum_drift_check', **_TICK)
def sum_drift_check_tick() -> None:
    """Ask for the day's recount that corrects any drift of the summaries of every project."""
    run_periodic('sum_drift_check', sum_compact.drift_tick())


@app.task(name='op.periodic.video_cache', **_TICK)
def video_cache_tick() -> None:
    """Fail dead video preparations and evict prepared versions over the cache bound."""
    run_periodic('video_cache', video_cache.tick())


@app.task(name='op.periodic.video_dispatch', **_TICK)
def video_dispatch_tick() -> None:
    """Queue the video analysis jobs the engines have room for, fresh videos first."""
    run_periodic('video_dispatch', video_dispatch.tick())


@app.task(name='op.periodic.video_prepare', **_TICK)
def video_prepare_tick() -> None:
    """Start the job that makes the video versions the app is about to show, ahead of any request."""
    run_periodic('video_prepare', video_prepare.tick())


@app.task(name='op.periodic.video_transcript', **_TICK)
def video_transcript_tick() -> None:
    """Start the sweep of the connection to OpenTranscribe (probe it, poll the files sent, send the rest)."""
    run_periodic('video_transcript', video_transcript.tick())


@app.task(name='op.periodic.video_transcript_refresh', **_TICK)
def video_transcript_refresh_tick() -> None:
    """Start the sweep that also reads the week-old transcripts again (speakers named since)."""
    run_periodic('video_transcript_refresh', video_transcript.daily_tick())


@app.task(name='op.periodic.keyword_import', **_TICK)
def keyword_import_tick() -> None:
    """Start the read-keyword import of each library that has photos above its mark."""
    run_periodic('keyword_import', keyword_import.tick())


@app.task(name='op.periodic.library_person_assign', **_TICK)
def library_person_assign_tick() -> None:
    """Start the assignment of new faces in every library project with photos waiting."""
    run_periodic('library_person_assign', library_person_assign.tick())


@app.task(name='op.periodic.library_trash_expire', **_TICK)
def library_trash_expire_tick() -> None:
    """Start the erase of the photos that outlived the trash retention, in each library that has any."""
    run_periodic('library_trash_expire', library_trash.tick())


@app.task(name='op.periodic.library_source_scan', **_TICK)
def library_source_scan_tick() -> None:
    """Start the scan for moved and deleted source files in every library that has a folder source."""
    run_periodic('library_source_scan', library_source_scan.tick())


@app.task(name='op.periodic.library_places', **_TICK)
def library_places_tick() -> None:
    """Start the place job in every library project with photos waiting for a place."""
    run_periodic('library_places', library_places.tick())


@app.task(name='op.periodic.library_events', **_TICK)
def library_events_tick() -> None:
    """Start the events job in every library project with photos the events ledger has not closed."""
    run_periodic('library_events', library_events.tick())


@app.task(name='op.periodic.library_memories', **_TICK)
def library_memories_tick() -> None:
    """Start the nightly memories build in every library whose memories are switched on."""
    run_periodic('library_memories', library_memories.tick())


@app.task(name='op.periodic.library_graph', **_TICK)
def library_graph_tick() -> None:
    """Start the nightly memories graph build in every library."""
    run_periodic('library_graph', library_graph.tick())


@app.task(name='op.periodic.library_captions', **_TICK)
def library_captions_tick() -> None:
    """Start a bounded run of the photo-caption job in every library with a photo to caption."""
    run_periodic('library_captions', library_captions.tick())


@app.task(name='op.periodic.library_meanings', **_TICK)
def library_meanings_tick() -> None:
    """Start the daily meanings build in every library with photos waiting for it."""
    run_periodic('library_meanings', library_meanings.tick())


@app.task(name='op.periodic.library_meanings_incremental', **_TICK)
def library_meanings_incremental_tick() -> None:
    """Start a meanings build in every library whose newest photos wait for it (any ingest path)."""
    run_periodic('library_meanings_incremental', library_meanings.incremental_tick())


@app.task(name='op.periodic.library_calendar', **_TICK)
def library_calendar_tick() -> None:
    """Start the calendar sync of every connected Google account in each library."""
    run_periodic('library_calendar', library_calendar.tick())


@app.task(name='op.periodic.library_render_sweep', **_TICK)
def library_render_sweep_tick() -> None:
    """Start the render sweep in every library that has a render with a file."""
    run_periodic('library_render_sweep', library_render.tick())


@app.task(name='op.periodic.library_print_sweep', **_TICK)
def library_print_sweep_tick() -> None:
    """Start the print sweep in every library that has a print output with a file."""
    run_periodic('library_print_sweep', library_print.tick())


@app.task(name='op.periodic.library_exclusion', **_TICK)
def library_exclusion_tick() -> None:
    """Audit the person rules of every library and start a sweep where a person changed."""
    run_periodic('library_exclusion', library_exclusion.tick())


@app.task(name='op.periodic.project_size_reconcile', **_TICK)
def project_size_reconcile_tick() -> None:
    """Start the recount of the kept data sizes of every project."""
    run_periodic('project_size_reconcile', project_size_reconcile.tick())


@app.task(name='op.periodic.project_delete_sweep', **_TICK)
def project_delete_sweep_tick() -> None:
    """Start the finish of every delete left `deleting` with no live finish."""
    run_periodic('project_delete_sweep', project_delete_sweep.tick())


@app.task(name='op.periodic.region_text_vote', **_TICK)
def region_text_vote_tick() -> None:
    """Start the vote over the frames of one object in each project whose readings have settled."""
    run_periodic('region_text_vote', region_text_vote.tick())


@app.task(name='op.periodic.plate_text_purge', **_TICK)
def plate_text_purge_tick() -> None:
    """Start the purge of plate text in each library whose effective mode is off while it still holds a reading."""
    run_periodic('plate_text_purge', plate_text_purge.tick())


@app.task(name='op.periodic.plate_text_retention', **_TICK)
def plate_text_retention_tick() -> None:
    """Start the purge of plate text older than the project's "keep for N days" setting."""
    run_periodic('plate_text_retention', plate_text_retention.tick())


@app.task(name='op.periodic.staged_analysis', **_TICK)
def staged_analysis_tick() -> None:
    """Start the follow-up of a staged ingest in each library that still has pending face or text analysis."""
    run_periodic('staged_analysis', staged_analysis.tick())


@app.task(name='op.periodic.library_zip_expire', **_TICK)
def library_zip_expire_tick() -> None:
    """Remove the zips of every library that are past their 72 hours."""
    run_periodic('library_zip_expire', library_zip_expire.tick())


@app.task(name='op.periodic.library_statistics', **_TICK)
def library_statistics_tick() -> None:
    """Start the nightly statistics job in every library."""
    run_periodic('library_statistics', library_statistics.tick())


@app.task(name='op.periodic.library_health', **_TICK)
def library_health_tick() -> None:
    """Start the nightly health check in every library."""
    run_periodic('library_health', library_health.tick())


@app.task(name='op.periodic.library_automation', **_TICK)
def library_automation_tick() -> None:
    """Start the rule run in every library that has an enabled rule."""
    run_periodic('library_automation', library_automation.tick())


@app.task(name='op.periodic.phone_sync_prune', **_TICK)
def phone_sync_prune_tick() -> None:
    """Drop the phone sync tombstones no phone seen within the retention still needs, in every library."""
    run_periodic('phone_sync_prune', phone_prune.tick())


@app.task(name='op.periodic.phone_marks_reconcile', **_TICK)
def phone_marks_reconcile_tick() -> None:
    """Start the daily phone marks reconcile in every library with an enabled hide rule."""
    run_periodic('phone_marks_reconcile', phone_reconcile.tick())


@app.task(name='op.periodic.accounts_delete', **_TICK)
def accounts_delete_tick() -> None:
    """Carry out the deletion of people whose grace has ended: their libraries, then the tombstone."""
    run_periodic('accounts_delete', accounts_delete.tick())


@app.task(name='op.periodic.accounts_prune', **_TICK)
def accounts_prune_tick() -> None:
    """Delete expired sessions and sign-in flows and the audit rows past 400 days."""
    run_periodic('accounts_prune', accounts_prune.tick())


@app.task(name='op.periodic.share_notify', **_TICK)
def share_notify_tick() -> None:
    """Send the due emails of sharing: invitations, digests of new photos, comments, partner shares and setup links."""
    run_periodic('share_notify', share_notify.tick())


@app.task(name='op.periodic.share_sweep', **_TICK)
def share_sweep_tick() -> None:
    """Delete the expired and revoked visitor sessions of links and the share zip files past their 24 hours."""
    run_periodic('share_sweep', share_sweep.tick())


@app.task(name='op.periodic.outbound_sweep', **_TICK)
def outbound_sweep_tick() -> None:
    """Start the sweep of the burned copies in each library."""
    run_periodic('outbound_sweep', outbound_tick.tick())
