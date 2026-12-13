"""The job ``library_video_objects``: the follow-up pass over the analysed videos of a library (plan 15 section 4.4).

One project-wide job, not one per video. Its work list is the analysis ledger: the analysed videos whose
``video_track_places`` row is missing, is another analyser's or is not ``done`` (step 1, :mod:`src.services.library.video.
track_places`: the time and place of every object track). A later step adds its own ledger kind to the same walk. A
killed, paused or sliced job resumes at its cursor, and a run after new analyses places only those videos.

The job walks the videos in key order and, when it reaches the end, asks the work list again from the start: a video
analysed again while the job ran sits behind the cursor and is found by that second walk, which ends the job only
when it settles nothing. A video whose analysis is rewound while the job runs is left for the analysis that rewound
it, which starts the pass again when it ends. Counts only: no position is logged or put in a job row.

It shares the exclusive group of the other writers of readings (``region_text_write``) over the whole project, so it
never runs beside a plate pass, a re-read, a vote or a purge. A start that finds the group busy is not an error: the
job in the group walks the same ledger, and the next analysis that ends starts the pass again.

It is started when the analysis of a video ends (the analysis job's follow-ups, :data:`START_KEY` with the analysis
job's id as the idempotency key so a redelivery starts one).
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import video_track_places as places
from src.services.jobs.bound import bound_job_project
from src.services.library.query import library_scope
from src.services.library.video import track_places
from src.tasks.runtime.context import JobResult, Paused, Yield


if TYPE_CHECKING:
    from src.tasks.runtime.context import JobContext

JOB_KIND: Final = 'library_video_objects'
REQUESTER: Final = 'library-video-objects'
START_KEY: Final = f'{JOB_KIND}:run:{{run}}'
"""The idempotency key of a start after the analysis job ``run``: a redelivery of that job starts one pass."""
STAGE: Final = 'placing video tracks'
PAGE: Final = 50
"""Videos per page: one transaction each, a checkpoint and a progress line per page."""


def _empty_counts() -> dict[str, int]:
    return {'videos': 0, 'tracks': 0, 'not_analysed': 0}


async def _place_page(
    ctx: JobContext,
    project: uuid.UUID,
    page: list[places.WaitingVideo],
    analyser: int,
    counts: dict[str, int],
) -> tuple[int, int]:
    """Place each video of the page in its own transaction until the job is asked to stop; ``(settled, reached)``:
    the videos settled and the videos of the page gone through, so the cursor never passes one that was not."""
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


async def _walk(
    ctx: JobContext,
    project: uuid.UUID,
    analyser: int,
    state: dict[str, Any],
    counts: dict[str, int],
) -> JobResult | Yield | Paused | None:
    """The work list in pages until a whole walk settles nothing; ``None`` then, else how the delivery ends early (the
    checkpoint holds where to go on)."""
    while True:
        if ctx.cancelled():
            return JobResult({'cancelled': True, **counts})
        if ctx.paused():
            return Paused()
        async with ctx.session() as session:
            page = await places.videos_needing_places(
                session,
                project,
                analyser_id=analyser,
                after_video_key=state['after'],
                limit=PAGE,
            )
        if not page:
            if state['settled'] == 0:
                return None
            state.update(after=0, settled=0)
            await ctx.checkpoint(state | {'counts': counts})
            continue
        settled, reached = await _place_page(ctx, project, page, analyser, counts)
        state['settled'] += settled
        if reached:
            state['after'] = page[reached - 1].video_key
        await ctx.checkpoint(state | {'counts': counts})
        await ctx.progress(counts['videos'], None, STAGE, counts)
        if ctx.slice_due():
            return Yield()


async def run_job(ctx: JobContext) -> JobResult | Yield | Paused | dict[str, int]:
    """``library_video_objects``: place the tracks of the videos the ledger has not closed (see the module doc)."""
    async with bound_job_project(ctx) as project:
        async with ctx.session() as session:
            analyser = await track_places.places_analyser(session)
        saved: dict[str, Any] = dict(ctx.resume_from or {})
        state = {'after': int(saved.get('after', 0)), 'settled': int(saved.get('settled', 0))}
        counts = {**_empty_counts(), **saved.get('counts', {})}
        outcome = await _walk(ctx, project, analyser, state, counts)
        return counts if outcome is None else outcome
