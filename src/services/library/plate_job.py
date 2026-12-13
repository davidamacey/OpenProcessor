"""The job ``library_plate_text``: read the plates of the library's photos, and start it when work appears.

The job walks the two work lists of :mod:`src.services.library.plate_pass` (the box pass, then the
reading pass) a page of photos at a time in key order. The work list is the analysis ledger, so a killed,
paused or sliced job resumes where it was and a run after new photos reads only those; a changed detector
re-searches, a changed reader set re-reads the stored boxes (:func:`~src.services.library.plate_pass.make_plan`).
Counts and codes only: no reading is logged or put in a job row.

It does nothing while the library's text-on-objects mode is ``off`` (the person turned plate reading off, or the
deployment ceiling did), while the library's processing choice has ``detect`` off (a plate is found on a vehicle,
and no vehicle is detected) and while the plate detector is not installed: it never stores a "nothing found" it
did not look for. A photo stored while ``detect`` was off (its ``detector`` ledger row says ``stage_off``) is not on
its work list for the same reason. An engine that is down raises and the job retries. It shares the exclusive group of the other
writers of readings (``region_text_write``), so it never runs beside a re-read, a vote or a purge.

It is started when a photo run of the library ends and when a reprocess ends (:func:`start_after_run`), when the
library turns plates back on (:func:`start_for_mode_on`), and by the queues page's stage run; the idempotency key is
the finished job's id (or the settings revision), so a redelivery starts one.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, Final

from src.app.resources import job_frame_engine_pool, job_triton_pool
from src.config.library_plates import LIBRARY_PLATE_PROFILE
from src.config.plate_text import PLATE_DETECTOR_MODEL
from src.config.project_context import current_project
from src.db.repos.analysers import photos_needing
from src.db.repos.region_text import finish_run, open_run
from src.db.session import async_session_factory, project_tx
from src.services.curation import processing_store
from src.services.curation.plate_text_mode import project_mode
from src.services.curation.region_text_reread import COUNT_NAMES, ENGINE_CLIENT
from src.services.detection.cascade_detect.ocr_recognizer import (
    OcrUnavailableError,
    PaddleOcrTextRecognizer,
)
from src.services.detection.region_text_read import model_installed
from src.services.jobs.bound import bound_job_project
from src.services.library import plate_pass as passes
from src.services.models.job_pool import triton_pool_for_job
from src.services.periodic.runner import start_job_or_busy
from src.tasks.runtime.context import JobResult, Paused, Yield


if TYPE_CHECKING:
    from src.tasks.runtime.context import JobContext

JOB_KIND: Final = 'library_plates'
REQUESTER: Final = 'library-plate-text'
STAGE: Final = 'reading plates'
PAGE: Final = 100
"""Photos per page: at most 100 searches, or 100 photos' plates read, between two checkpoints."""

BOXES_PHASE: Final = 'boxes'
READ_PHASE: Final = 'read'


def _empty_counts() -> dict[str, int]:
    return dict.fromkeys((*passes.OWN_COUNTS, *COUNT_NAMES), 0)


async def _open_run(ctx: JobContext, project: uuid.UUID, plan: passes.Plan) -> uuid.UUID:
    async with ctx.session() as session:
        return await open_run(
            session,
            project,
            trigger='library_pass',
            reader='pair',
            reader_version=plan.profile.text_line_reader_version,
            created_by='job',
            job_id=ctx.job_id,
            params={},
        )


async def _walk(
    ctx: JobContext,
    project: uuid.UUID,
    plan: passes.Plan,
    state: dict[str, Any],
    counts: dict[str, int],
) -> JobResult | Yield | Paused | None:
    """Both work lists in turn; ``None`` when both are done, else how the delivery ends early (the checkpoint
    holds where to go on). The reading pass opens its run when its first page holds a photo."""
    ocr = PaddleOcrTextRecognizer(plan.profile)
    while state['phase'] in (BOXES_PHASE, READ_PHASE):
        phase = state['phase']
        if ctx.cancelled():
            return JobResult({'cancelled': True, **counts})
        if ctx.paused():
            return Paused()
        kind, analyser = (
            (passes.BOXES_KIND, plan.boxes_analyser)
            if phase == BOXES_PHASE
            else (passes.READ_KIND, plan.read_analyser)
        )
        async with ctx.session() as session:
            keys = await photos_needing(
                session,
                project,
                kind=kind,
                analyser_id=analyser,
                after_photo_key=state['after'],
                limit=PAGE,
                detected_only=True,
            )
        if not keys:
            state.update(phase=READ_PHASE if phase == BOXES_PHASE else 'done', after=0)
            await ctx.checkpoint(state | {'counts': counts})
            continue
        if phase == BOXES_PHASE:
            await passes.find_plates(ctx, project, keys, plan, counts)
        else:
            if state.get('run_id') is None:
                state['run_id'] = str(await _open_run(ctx, project, plan))
            await passes.read_plates(
                ctx, project, keys, plan, ocr, uuid.UUID(state['run_id']), counts
            )
        state['after'] = keys[-1]
        await ctx.checkpoint(state | {'counts': counts})
        await ctx.progress(counts['photos'], None, STAGE, counts)
        if ctx.slice_due():
            return Yield()
    return None


async def run_job(ctx: JobContext) -> JobResult | Yield | Paused | dict[str, int]:
    """``library_plate_text``: find and read the plates of the photos the ledger has not closed (see the
    module doc)."""
    async with bound_job_project(ctx) as project:
        async with ctx.session() as session:
            if await project_mode(session, project) == 'off':
                return {'skipped': 1, 'off': 1}
            if not await processing_store.runs_stage(session, project, 'library', 'detect'):
                return {'skipped': 1, 'detect_off': 1}
        if not await model_installed(PLATE_DETECTOR_MODEL):
            return {'skipped': 1, 'detector_missing': 1}
        async with ctx.session() as session:
            plan = await passes.make_plan(session)
        saved: dict[str, Any] = dict(ctx.resume_from or {})
        state = {
            'phase': saved.get('phase', BOXES_PHASE),
            'after': int(saved.get('after', 0)),
            'run_id': saved.get('run_id'),
        }
        counts = {**_empty_counts(), **saved.get('counts', {})}
        engine = await ctx.client(ENGINE_CLIENT)
        with job_frame_engine_pool(engine), job_triton_pool(await triton_pool_for_job(ctx)):
            outcome = await _walk(ctx, project, plan, state, counts)
        if outcome is not None:
            return outcome
        if state.get('run_id') is not None:
            async with ctx.session() as session:
                await finish_run(session, project, uuid.UUID(state['run_id']), counts)
    return counts


async def wants_run(project: uuid.UUID) -> bool:
    """Whether a start is worth a job: the library reads plates (mode not ``off``), the detector is installed and a
    photo waits on either ledger. An unreachable Triton is "not now": the work list is the ledger, so the next
    start (the next photo run, the stages page) finds it again."""
    async with async_session_factory()() as session, project_tx(session, project):
        if await project_mode(session, project) == 'off':
            return False
        if not await processing_store.runs_stage(session, project, 'library', 'detect'):
            return False
        try:
            if not await model_installed(PLATE_DETECTOR_MODEL):
                return False
            plan = await passes.make_plan(session, LIBRARY_PLATE_PROFILE)
        except OcrUnavailableError:
            return False
        return await passes.waiting(session, project, plan)


async def start_for_mode_on(project_id: uuid.UUID, revision: int) -> bool:
    """Start the job after a library's plate mode went from ``off`` back to ``raw`` (privacy settings ``revision``);
    ``True`` when one was started. The photos that arrived while plates were off are on the ledger's work list, so the
    pass reads only those. ``job_busy`` is not an error: the job in the group walks the same ledger."""
    if not await wants_run(project_id):
        return False
    return await start_job_or_busy(
        project_id, JOB_KIND, f'{JOB_KIND}:mode_on:{revision}', requested_by=REQUESTER
    )


async def start_after_run(project_id: uuid.UUID, run_id: uuid.UUID) -> bool:
    """Start the job after the job ``run_id`` (a photo run, a reprocess) of the bound project ended; ``True`` when
    one was started. Only a library starts one; ``job_busy`` (a job, a re-read or a purge holds the group) is
    not an error: the job in the group walks the same ledger."""
    if current_project().record.kind != 'library':
        return False
    if not await wants_run(project_id):
        return False
    return await start_job_or_busy(
        project_id,
        JOB_KIND,
        f'{JOB_KIND}:run:{run_id}',
        requested_by=REQUESTER,
        parent_job_id=run_id,
    )
