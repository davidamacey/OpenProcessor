"""Tasks of lane 4C: project delete, ingest and the open-vocabulary drain.

Each handler calls the family's existing coroutine with clients from the job context, never from
a request (stage 4 recipe step 3). Client factories are injected here and not in
``src/tasks/runtime/`` (review R-2).
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from typing import TYPE_CHECKING, Any

from src.core.logging import get_logger
from src.db.session import async_session_factory, system_actor
from src.tasks.runtime.context import JobResult
from src.tasks.runtime.register import register_job


if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from src.services.projects.lifecycle_checks import JobRef
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)


async def bound_project(ctx: JobContext) -> AbstractContextManager[Any]:
    """Bind the job's project for the handler (a worker has no request to bind it)."""
    from src.config.project_context import bind_project
    from src.services.projects.registry import ProjectRegistry

    registry = ProjectRegistry()
    await registry.ensure_fresh()
    record = registry.get(str(ctx.project_slug))
    if record is None:
        raise LookupError(f'no project {ctx.project_slug!r} for job {ctx.job_id}')
    return bind_project(record)


async def project_delete(ctx: JobContext) -> dict[str, Any]:
    """Finish the delete of ``params['slug']``; the rows go in batches with progress in the job."""
    from src.services.events.publish import apublish_global_event
    from src.services.projects.delete import delete_project_finish

    slug = str(ctx.params['slug'])

    async def waiting_for(jobs: list[JobRef]) -> None:
        await ctx.progress(
            0, None, 'waiting_for_jobs', {'jobs': [{'kind': j.kind, 'id': j.id} for j in jobs]}
        )

    async def rows_deleted(table: str, deleted: int) -> None:
        await ctx.checkpoint({'table': table, 'deleted': deleted})
        await ctx.progress(0, None, 'rows', {'table': table, 'deleted': deleted})

    # The route authorised the delete (project owner). The purge removes every row of the project,
    # the starter's own membership among them; as that person every later bind of the project
    # would be refused (not_a_member) and the row would stay 'deleting'. The finish of an
    # authorised delete is the system's, as is the sweep's resume of a stranded one.
    with system_actor(f'project delete finish {slug}'):
        finished = await delete_project_finish(
            slug=slug,
            force=bool(ctx.params.get('force')),
            on_rows_deleted=rows_deleted,
            on_waiting=waiting_for,
        )
    cleanup = finished.mlflow_cleanup.to_wire()
    await apublish_global_event(
        'project.deleted',
        target=slug,
        status=finished.record.status,
        revision=finished.record.revision,
        mlflow_cleanup=cleanup,
    )
    return {'project': slug, 'mlflow_cleanup': cleanup}


async def open_vocab_drain(ctx: JobContext) -> dict[str, Any]:
    """Run the active open-vocabulary set over every ``pending`` image of the project."""
    from src.services.curation.open_vocab_ingest import drain_pending
    from src.services.detection.segmenter_http import segment_image_prompts_http
    from src.services.models.model_wait import ModelWaitCancelledError, retry_while_models_load

    with await bound_project(ctx):
        service = await (await ctx.client('ingest')).service()

        async def batch_done(tried: int) -> None:
            await ctx.progress(tried, None, 'drain')

        try:
            return await retry_while_models_load(
                lambda: drain_pending(
                    service,
                    segment_image_prompts_http,
                    should_stop=ctx.cancelled,
                    on_batch=batch_done,
                ),
                ctx,
                done=0,
            )
        except ModelWaitCancelledError:
            return {'drained': 0, 'segmenter_down': 0, 'cancelled': 1}


async def bulk_ingest_run(ctx: JobContext) -> JobResult:
    """Drain the source's queue through the ingest route; a resume continues the counts."""
    from src.config import get_curation_config
    from src.services.curation.bulk_ingest.ledger import DbLedger
    from src.services.curation.bulk_ingest.limits import loopback_url
    from src.services.curation.bulk_ingest.runner import (
        BulkIngestRun,
        BulkOptions,
        ended_with_errors,
    )
    from src.services.curation.bulk_ingest.s3_listing import ScanResult, ScanStoppedError
    from src.services.curation.bulk_ingest.sender import url_sender
    from src.services.curation.bulk_ingest.source_scan import scan_source
    from src.services.curation.bulk_ingest.sources import load_source, source_queue

    with await bound_project(ctx):
        source = await load_source(str(ctx.params['source_id']))
        if source is None:
            raise LookupError(f'no ingest source {ctx.params["source_id"]!r}')
        queue = source_queue(source)
        if ctx.resume_from is None and ctx.params.get('fresh'):
            await asyncio.to_thread(queue.requeue_all)
        # the claims of a run that died: handed back, and the run settles a photo it stored for one
        # of them as its own ingest when the route answers ``duplicate``
        await asyncio.to_thread(queue.release_claims)
        scanned = ScanResult()
        if ctx.params.get('scan'):
            # a stop request ends the scan early: the files queued so far are still drained
            with contextlib.suppress(ScanStoppedError):
                scanned = await asyncio.to_thread(
                    scan_source, source, should_stop=ctx.cancelled, full=source.one_shot
                )
        options = BulkOptions(**ctx.params['options'])
        sender = url_sender(
            loopback_url(),
            api_prefix=get_curation_config().api_prefix,
            project=str(ctx.project_slug),
            objects=source.backend == 's3',
            stages=options.stages,
        )
        assert ctx.project_id is not None  # a project-scoped kind
        try:
            run = BulkIngestRun(
                sender=sender,
                ledger=DbLedger(
                    ctx.session,
                    uuid.UUID(source.source_id),
                    ctx.job_id,
                    project_id=ctx.project_id,
                    fencing_token=ctx.fencing_token,
                ),
                reporter=ctx,
                options=options,
                run_id=str(ctx.job_id),
                prior=ctx.resume_from,
                unreadable=scanned.unreadable,
                unreadable_samples=scanned.unreadable_samples,
            )
            result = await run.run()
        finally:
            await sender.aclose()
        if not result['cancelled']:
            await _start_after_library_run(ctx)
    return JobResult(result, with_errors=ended_with_errors(result))


async def _start_after_library_run(ctx: JobContext) -> None:
    """The photo run of a library is done: its videos, GPX files and members are read next, a
    library with faces and no full grouping run gets one, and a library with no stacks yet gets its
    first near-duplicate build, a library that reads the names files gave faces applies them, and a
    library with meanings on and photos waiting gets its meanings build, so a photo that arrived by day
    reaches the albums and memories without the night's build, a library that reads plates gets its
    plate pass, and a library with no statistics snapshot or health check yet gets the first of each. A start that fails does not fail the finished run: the ticks start the first two and the
    meanings build again, and the next run end the third."""
    from sqlalchemy.exc import SQLAlchemyError

    from src.core.exceptions import RequestRejectedError
    from src.services.library import first_reports, identity_text_job, stack_chain
    from src.services.library.meanings import chain as meanings_chain
    from src.services.library.metadata import chain as metadata_chain, face_regions, motion_photos
    from src.services.library.people import chain as people_chain

    assert ctx.project_id is not None  # a project-scoped kind
    for name, start in (
        ('library_metadata_scan', metadata_chain.start_after_run),
        ('library_people_group', people_chain.start_after_run),
        ('near_dup_score', stack_chain.start_after_run),
        ('library_face_regions', face_regions.start_after_run),
        ('library_motion_photos', motion_photos.start_after_run),
        ('library_meanings_build', meanings_chain.start_after_run),
        ('library_identity_text', identity_text_job.start_after_run),
        ('library_first_reports', first_reports.start_after_run),
    ):
        try:
            await start(ctx.project_id, ctx.job_id)
        except (RequestRejectedError, SQLAlchemyError, OSError) as exc:
            logger.warning(
                'library_chain_not_started', job=name, run=str(ctx.job_id), error=str(exc)
            )


async def source_poll(ctx: JobContext) -> dict[str, Any]:
    """One watcher pass over a source: scan into its queue, then start a run if rows are pending."""
    from src.services.curation.bulk_ingest.dispatcher import backoff_s
    from src.services.curation.bulk_ingest.object_store import (
        ObjectStoreError,
        S3NotAllowedError,
        S3NotConfiguredError,
    )
    from src.services.curation.bulk_ingest.s3_listing import ScanStoppedError
    from src.services.curation.bulk_ingest.source_runs import BulkBusyError, start_source_run
    from src.services.curation.bulk_ingest.source_scan import scan_source
    from src.services.curation.bulk_ingest.sources import load_source, source_queue

    with await bound_project(ctx):
        source = await load_source(str(ctx.params['source_id']))
        if source is None:
            return {'source': 'removed'}
        queue = source_queue(source)
        try:
            await asyncio.to_thread(scan_source, source, should_stop=ctx.cancelled)
        except ScanStoppedError:
            return {'stopped': True}
        except (ObjectStoreError, S3NotAllowedError, S3NotConfiguredError, OSError) as exc:
            failures = int(await asyncio.to_thread(queue.meta_get, 'failures', 0) or 0) + 1
            await asyncio.to_thread(
                queue.meta_update,
                {
                    'failures': failures,
                    'last_poll_error': f'{type(exc).__name__}: {exc}'[:300],
                    'backoff_until': time.time() + backoff_s(failures),
                },
            )
            logger.warning('ingest_source_poll_failed', source=source.source_id, error=str(exc))
            return {'failed': True, 'failures': failures}
        await asyncio.to_thread(
            queue.meta_update, {'failures': 0, 'last_poll_error': None, 'backoff_until': None}
        )
        counts = await asyncio.to_thread(queue.counts)
        assert ctx.project_id is not None  # a project-scoped kind
        started = False
        if counts['pending'] > 0:
            async with async_session_factory()() as session:
                try:
                    await start_source_run(session, ctx.project_id, source, scan=False)
                    started = True
                except BulkBusyError:
                    pass  # a run holds the project; it drains what the scan queued
        return {'pending': counts['pending'], 'run_started': started}


async def _ingest() -> Any:
    from src.tasks import jobs_a_support

    return await jobs_a_support.worker_ingest()


register_job('project_delete', project_delete)
register_job(
    'open_vocab_drain',
    open_vocab_drain,
    client_factories={'ingest': _ingest},
)
register_job('bulk_ingest_run', bulk_ingest_run)
register_job('source_poll', source_poll)
