"""The queued reprocess job (``detect`` / ``embed`` over many images).

The start route inserts a ``reprocess`` row through ``start_job`` and stores the resolved image
ids in ``job_items`` in the same transaction; a Celery worker runs :func:`run_reprocess`. The
run is resumable: after each slice of images it writes ``{'done', 'results'}`` as the job's
checkpoint, so a delivery that dies (worker stop, the reaper's rule a) continues at the next
slice instead of starting over. The photos are read by their ids at each slice, so the run works
from the record as it is then.
"""

from __future__ import annotations

import time
from functools import partial
from typing import TYPE_CHECKING, Any

from src.core.exceptions import RequestRejectedError
from src.db.repos import job_items
from src.db.session import async_session_factory
from src.services.curation.reprocess_embed_spec import EmbedSpec
from src.services.curation.reprocess_images import process_images
from src.services.curation.reprocess_models import (
    ReprocessJobInfo,
    ReprocessScope,
    ReprocessScopeResult,
)
from src.services.jobs.service import start_job
from src.services.models.model_wait import ModelWaitCancelledError, retry_while_models_load


if TYPE_CHECKING:
    import uuid
    from datetime import datetime

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.jobs import JobRow
    from src.schemas.jobs import JobView
    from src.services.curation.ingest import CurationIngestService
    from src.tasks.runtime.context import JobContext

KIND = 'reprocess'
SLICE_IMAGES = 256
"""Images between two checkpoints (four chunks of ``process_images``)."""
ACTIVE = frozenset({'queued', 'running', 'paused', 'cancelling'})
_POLL_AFTER_S = 2


async def start(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    request: dict[str, Any],
    scopes: list[ReprocessScope],
    image_ids: list[str],
    embed: EmbedSpec | None = None,
    requested_by: str = 'api',
    idempotency_key: str | None = None,
) -> JobRow:
    """Queue the job (409 ``job_busy`` while another reprocess of the project is active). A start the system makes
    (the follow-up of a staged ingest) names itself in ``requested_by`` and carries its own ``idempotency_key``; a
    request's start takes the one the request bound."""
    params = {
        'request': request,
        'scopes': scopes,
        'embed': embed.model_dump() if embed is not None else None,
        'images_total': len(image_ids),
    }

    async def rows(inner: AsyncSession, job: JobRow) -> None:
        await job_items.add_items(inner, job.id, image_ids)

    started = await start_job(
        session,
        KIND,
        project,
        params=params,
        requested_by=requested_by,
        idempotency_key=idempotency_key,
        with_rows=rows,
    )
    return started.job


def _iso(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()


def job_info(view: JobView) -> ReprocessJobInfo:
    """The family's wire view of a ``reprocess`` job row."""
    params = view.params or {}
    progress = view.progress
    counters = progress.get('counters') or {}
    results = (view.result or {}).get('results') or []
    return ReprocessJobInfo(
        job_id=view.id,
        status=view.status,
        scopes=params.get('scopes') or [],
        images_total=int(params.get('images_total') or progress.get('total') or 0),
        images_done=int(progress.get('done') or 0),
        images_failed=int(counters.get('failed') or 0),
        error=view.error_message,
        started_at=_iso(view.started_at),
        updated_at=_iso(view.updated_at),
        finished_at=_iso(view.finished_at),
        results=[ReprocessScopeResult.model_validate(r) for r in results],
        poll_after_s=_POLL_AFTER_S if view.status in ACTIVE else None,
    )


def _merge(into: ReprocessScopeResult, part: ReprocessScopeResult) -> None:
    for name in ('selected', 'locked_skipped', 'queued', 'not_found', 'failed'):
        setattr(into, name, getattr(into, name) + getattr(part, name))
    for key, value in part.detail.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            into.detail[key] = value
        else:
            current = into.detail.get(key, 0)
            into.detail[key] = (current if isinstance(current, int | float) else 0) + value


def _failed_images(results: dict[ReprocessScope, ReprocessScopeResult]) -> int:
    return max((r.failed + r.not_found for r in results.values()), default=0)


RANK_KIND = 'library_stack_rank'


async def _rank_stacks_again(ctx: JobContext) -> None:
    """Start the library's stack rank job after the ``expressions`` scope finished (plan 17 section 3.5): the
    stored tops were chosen before the smile and eyes counts existed. The job's id keys the start, so a delivery
    that finishes twice starts one pass; a pass already running is left to run (it reads the counts as they are
    when it ranks each batch)."""
    try:
        async with async_session_factory()() as session:
            await start_job(
                session,
                RANK_KIND,
                ctx.project_id,
                params={},
                parent_job_id=ctx.job_id,
                requested_by=KIND,
                idempotency_key=f'{RANK_KIND}:after_expressions:{ctx.job_id}',
            )
    except RequestRejectedError as exc:
        if not (isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy'):
            raise


async def run_reprocess(
    ctx: JobContext, service: CurationIngestService
) -> tuple[dict[str, Any], bool]:
    """Execute the job: the existing :func:`process_images`, slice by slice, resumable.

    Returns the result mapping and whether any image failed (the handler wraps it)."""
    params = ctx.params
    scopes: list[ReprocessScope] = list(params['scopes'])
    embed = EmbedSpec(**params['embed']) if params.get('embed') else None
    total = int(params['images_total'])
    cursor = ctx.resume_from or {}
    done = int(cursor.get('done', 0))
    results = {s: ReprocessScopeResult(scope=s) for s in scopes}
    for stored in cursor.get('results', []):
        part = ReprocessScopeResult.model_validate(stored)
        results[part.scope] = part
    resumed_at = done
    started = time.monotonic()
    cancelled = False
    while done < total:
        if ctx.cancelled():
            cancelled = True
            break
        async with ctx.session() as session:
            ids = await job_items.read_items(session, ctx.job_id, start=done, limit=SLICE_IMAGES)
        if not ids:
            raise RuntimeError(f'job_items holds {done} of the {total} images of this job')
        try:
            parts, cancelled = await retry_while_models_load(
                partial(
                    process_images,
                    service,
                    scopes=scopes,
                    image_ids=ids,
                    embed=embed,
                    should_cancel=ctx.cancelled,
                ),
                ctx,
                done=done,
                total=total,
            )
        except ModelWaitCancelledError:
            cancelled = True
            break
        for part in parts:
            _merge(results[part.scope], part)
        if cancelled:
            break
        done += len(ids)
        await ctx.checkpoint({'done': done, 'results': [r.model_dump() for r in results.values()]})
        await ctx.progress(done, total, 'processing', {'failed': _failed_images(results)})
    if not cancelled and 'expressions' in scopes:
        await _rank_stacks_again(ctx)
    wall = time.monotonic() - started
    images = done - resumed_at
    failed = any(r.failed or r.not_found for r in results.values())
    return (
        {
            'results': [r.model_dump() for r in results.values()],
            'cancelled': cancelled,
            'perf_summary': {
                'images': images,
                'wall_s': wall,
                'images_per_s': images / wall if wall > 0 else 0.0,
                'decode_routes': {},
                'stage_seconds': {},
                'pe_calls_per_image': 0.0,
                'servers': [],
            },
        },
        failed,
    )


__all__ = ['ACTIVE', 'KIND', 'SLICE_IMAGES', 'job_info', 'run_reprocess', 'start']
