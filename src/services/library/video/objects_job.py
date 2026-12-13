"""The job ``library_video_objects``: the follow-up pass over the analysed videos of a library (plan 15 section 4.4).

One project-wide job, not one per video. Its work list is the analysis ledger, in two steps run in turn:

1. the analysed videos whose ``video_track_places`` row is missing, is another analyser's or is not ``done``: the time
   and place of every object track (:mod:`src.services.library.video.track_places`);
2. while the library's ``plates`` stage is on and the plate detector is installed, the analysed videos whose analysis
   ran ``plates`` and whose ``video_object_reads`` row is not ``done``: the plates of every vehicle track on its best
   still (:mod:`src.services.library.video.video_plates`).

A killed, paused or sliced job resumes at its step and cursor, and a run after new analyses works only on those videos.

Each step walks the videos in key order and, when it reaches the end, asks its work list again from the start: a video
analysed again while the job ran sits behind the cursor and is found by that second walk, which ends the step only
when it settles nothing. A video whose analysis is rewound while the job runs is left for the analysis that rewound
it, which starts the pass again when it ends. Counts only: no position and no reading is logged or put in a job row.

It shares the exclusive group of the other writers of readings (``region_text_write``) over the whole project, so it
never runs beside a plate pass, a re-read, a vote or a purge. A start that finds the group busy is not an error: the
job in the group walks the same ledger, and when it completes the task wrapper starts the other pass if it has work
waiting (:mod:`src.services.library.region_chain`). The pass is started when the analysis of a video ends (the analysis
job's follow-ups, :data:`START_KEY` with the analysis job's id as the idempotency key so a redelivery starts one) and
when the library turns plates back on (:func:`start_for_mode_on`).
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from src.app.resources import job_frame_engine_pool, job_triton_pool
from src.clients.storage.roots import build_rooted_store
from src.config.library_plates import LIBRARY_PLATE_PROFILE
from src.config.plate_text import PLATE_DETECTOR_MODEL
from src.config.storage import storage_root_paths
from src.db.repos import video_plate_reads as reads, video_track_places as places
from src.db.session import async_session_factory, project_tx
from src.services.curation import processing_store
from src.services.curation.region_text_reread import ENGINE_CLIENT
from src.services.detection.cascade_detect.ocr_recognizer import (
    OcrUnavailableError,
    PaddleOcrTextRecognizer,
)
from src.services.detection.cascade_detect.region_detector import RegionDetector
from src.services.detection.region_text_read import model_installed
from src.services.jobs.bound import bound_job_project
from src.services.library.query import library_scope
from src.services.library.video import track_places, video_plates
from src.services.models.job_pool import triton_pool_for_job
from src.services.periodic.runner import start_job_or_busy
from src.tasks.runtime.context import JobResult, Paused, Yield


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

JOB_KIND: Final = 'library_video_objects'
REQUESTER: Final = 'library-video-objects'
START_KEY: Final = f'{JOB_KIND}:run:{{run}}'
"""The idempotency key of a start after the analysis job ``run``: a redelivery of that job starts one pass."""
PLACES_STEP: Final = 'places'
PLATES_STEP: Final = 'plates'
STAGE: Final = 'placing video tracks'
PLATES_STAGE: Final = 'reading video plates'
PAGE: Final = 50
"""Videos per page of step 1: one transaction each, a checkpoint and a progress line per page."""
PLATES_PAGE: Final = 10
"""Videos per page of step 2: each video holds up to 900 stills to search and read."""
STAGE_OFF: Final = 'stage_off'
DETECTOR_MISSING: Final = 'detector_missing'


def _empty_counts() -> dict[str, int]:
    return {'videos': 0, 'tracks': 0, 'not_analysed': 0}


@dataclass(frozen=True)
class _Step:
    """One step's work list and the way one page of it is worked, both closed over what the step runs under."""

    name: str
    label: str
    waiting: Callable[[AsyncSession, int], Awaitable[list[places.WaitingVideo]]]
    work: Callable[[list[places.WaitingVideo]], Awaitable[tuple[int, int]]]
    """Works the videos of a page until the job is asked to stop; ``(settled, reached)``: the videos settled and the
    videos of the page gone through, so the cursor never passes one that was not."""
    done: Callable[[], int]
    """The videos settled so far, for the progress line."""


async def _place_page(
    ctx: JobContext,
    project: uuid.UUID,
    page: list[places.WaitingVideo],
    analyser: int,
    counts: dict[str, int],
) -> tuple[int, int]:
    """Place each video of the page in its own transaction until the job is asked to stop; ``(settled, reached)``."""
    async with ctx.session() as session:
        policy = (await library_scope(session, project)).location_policy or 'store'
    settled = 0
    reached = 0
    for video in page:
        if ctx.cancelled() or ctx.paused():
            break
        async with ctx.session() as session:
            placed = await track_places.place_video(
                session, project, video.photo_key, analyser=analyser, policy=policy
            )
        reached += 1
        if placed is None:
            counts['not_analysed'] += 1
            continue
        settled += 1
        counts['videos'] += 1
        counts['tracks'] += placed
    return settled, reached


async def _read_page(
    ctx: JobContext,
    project: uuid.UUID,
    page: list[places.WaitingVideo],
    work: video_plates.PageWork,
) -> tuple[int, int]:
    """Find and read the plates of each video of the page in turn until the job is asked to stop; ``(settled,
    reached)``. A video the job stopped inside, or that was written as nothing, is not settled."""
    settled = 0
    reached = 0
    for video in page:
        done = await video_plates.read_video(
            ctx, project, video, work.plan, work.read_still, work.detector, work.ocr, work.counts
        )
        if done is None:
            break
        reached += 1
        settled += int(done)
    return settled, reached


async def _walk(
    ctx: JobContext,
    step: _Step,
    state: dict[str, Any],
    checkpoint: Callable[[], dict[str, Any]],
) -> JobResult | Yield | Paused | None:
    """The step's work list in pages until a whole walk settles nothing; ``None`` then, else how the delivery ends
    early (the checkpoint holds where to go on)."""
    while True:
        if ctx.cancelled():
            return JobResult({'cancelled': True, **checkpoint()['counts']})
        if ctx.paused():
            return Paused()
        async with ctx.session() as session:
            page = await step.waiting(session, state['after'])
        if not page:
            if state['settled'] == 0:
                return None
            state.update(after=0, settled=0)
            await ctx.checkpoint(checkpoint())
            continue
        settled, reached = await step.work(page)
        state['settled'] += settled
        if reached:
            state['after'] = page[reached - 1].video_key
        await ctx.checkpoint(checkpoint())
        await ctx.progress(step.done(), None, step.label, checkpoint()['counts'])
        if ctx.slice_due():
            return Yield()


async def _plates_skip(session: AsyncSession, project: uuid.UUID) -> str | None:
    """Why step 2 does not run now: the library's ``plates`` stage is off (the person turned plate reading off, the
    deployment's ceiling did, or the processing choice has ``detect`` off) or the plate detector is not installed. It
    never stores a "nothing found" it did not look for."""
    if not await processing_store.runs_stage(session, project, 'library', 'plates'):
        return STAGE_OFF
    if not await model_installed(PLATE_DETECTOR_MODEL):
        return DETECTOR_MISSING
    return None


def _still_reader() -> video_plates.ReadStill:
    store = build_rooted_store(storage_root_paths())

    async def read_still(key: str) -> bytes:
        def read() -> bytes:
            with store.open_read(key) as handle:
                data: bytes = handle.read()
            return data

        return await asyncio.to_thread(read)

    return read_still


def _snapshot(
    state: dict[str, Any], counts: dict[str, int], plate_counts: dict[str, int]
) -> Callable[[], dict[str, Any]]:
    """The checkpoint: the step and cursor, and both steps' counts."""

    def checkpoint() -> dict[str, Any]:
        merged = {**counts, **{f'plates_{k}': v for k, v in plate_counts.items() if v}}
        return {**state, 'counts': merged, 'places_counts': counts, 'plate_counts': plate_counts}

    return checkpoint


async def _run_places(
    ctx: JobContext,
    project: uuid.UUID,
    state: dict[str, Any],
    counts: dict[str, int],
    checkpoint: Callable[[], dict[str, Any]],
) -> JobResult | Yield | Paused | None:
    async with ctx.session() as session:
        analyser = await track_places.places_analyser(session)

    async def waiting(session: AsyncSession, after: int) -> list[places.WaitingVideo]:
        return await places.videos_needing_places(
            session, project, analyser_id=analyser, after_video_key=after, limit=PAGE
        )

    async def work(page: list[places.WaitingVideo]) -> tuple[int, int]:
        return await _place_page(ctx, project, page, analyser, counts)

    step = _Step(PLACES_STEP, STAGE, waiting, work, lambda: counts['videos'])
    return await _walk(ctx, step, state, checkpoint)


async def _run_plates(
    ctx: JobContext,
    project: uuid.UUID,
    state: dict[str, Any],
    plate_counts: dict[str, int],
    checkpoint: Callable[[], dict[str, Any]],
) -> JobResult | Yield | Paused | None:
    async with ctx.session() as session:
        if await _plates_skip(session, project) is not None:
            return None
        plan = await video_plates.make_plan(session, LIBRARY_PLATE_PROFILE)

    async def waiting(session: AsyncSession, after: int) -> list[places.WaitingVideo]:
        return await reads.videos_needing_reads(
            session, project, analyser_id=plan.analyser, after_video_key=after, limit=PLATES_PAGE
        )

    work_state = video_plates.PageWork(
        plan,
        _still_reader(),
        RegionDetector(plan.profile),
        PaddleOcrTextRecognizer(plan.profile),
        plate_counts,
    )

    async def work(page: list[places.WaitingVideo]) -> tuple[int, int]:
        return await _read_page(ctx, project, page, work_state)

    step = _Step(PLATES_STEP, PLATES_STAGE, waiting, work, lambda: plate_counts['videos'])
    engine = await ctx.client(ENGINE_CLIENT)
    with job_frame_engine_pool(engine), job_triton_pool(await triton_pool_for_job(ctx)):
        return await _walk(ctx, step, state, checkpoint)


async def run_job(ctx: JobContext) -> JobResult | Yield | Paused | dict[str, int]:
    """``library_video_objects``: place the tracks of the videos the ledger has not closed and read the plates on
    their vehicles' best stills (see the module doc)."""
    async with bound_job_project(ctx) as project:
        saved: dict[str, Any] = dict(ctx.resume_from or {})
        state = {
            'step': saved.get('step', PLACES_STEP),
            'after': int(saved.get('after', 0)),
            'settled': int(saved.get('settled', 0)),
        }
        counts = {**_empty_counts(), **saved.get('places_counts', {})}
        plate_counts = {
            **dict.fromkeys(video_plates.OWN_COUNTS, 0),
            **saved.get('plate_counts', {}),
        }
        checkpoint = _snapshot(state, counts, plate_counts)
        if state['step'] == PLACES_STEP:
            outcome = await _run_places(ctx, project, state, counts, checkpoint)
            if outcome is not None:
                return outcome
            state.update(step=PLATES_STEP, after=0, settled=0)
            await ctx.checkpoint(checkpoint())
        outcome = await _run_plates(ctx, project, state, plate_counts, checkpoint)
        if outcome is not None:
            return outcome
        merged: dict[str, int] = checkpoint()['counts']
        return merged


async def wants_run(project: uuid.UUID) -> bool:
    """Whether a start is worth a job: an analysed video waits on the ledger of either step (step 2 only while the
    library's ``plates`` stage is on and the detector is installed). An unreachable Triton is "not now": the work list is
    the ledger, so the next start finds it again."""
    async with async_session_factory()() as session, project_tx(session, project):
        analyser = await track_places.places_analyser(session)
        if await places.videos_needing_places(session, project, analyser_id=analyser, limit=1):
            return True
        try:
            if await _plates_skip(session, project) is not None:
                return False
            plan = await video_plates.make_plan(session, LIBRARY_PLATE_PROFILE)
        except OcrUnavailableError:
            return False
        return bool(
            await reads.videos_needing_reads(session, project, analyser_id=plan.analyser, limit=1)
        )


async def start_for_mode_on(project_id: uuid.UUID, revision: int) -> bool:
    """Start the pass after a library's plate mode went from ``off`` back to ``raw`` (privacy settings ``revision``);
    ``True`` when one was started. The videos analysed while plates were off are not on the reads work list (their
    analysis kept no best stills), so only the videos that wait on a ledger are worked. ``job_busy`` is not an error:
    the job in the group walks the same ledger."""
    if not await wants_run(project_id):
        return False
    return await start_job_or_busy(
        project_id, JOB_KIND, f'{JOB_KIND}:mode_on:{revision}', requested_by=REQUESTER
    )
