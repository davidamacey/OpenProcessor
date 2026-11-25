"""``op.periodic.region_text_vote``: start the vote once readings newer than the last vote have settled.

Nothing on the region pass's write path says that readings exist. The tick reads the highest key of
the stored readings (:func:`src.db.repos.vote_results.readings_mark`) and compares it with the marks
in the project's ``region_text_vote_marker`` state row (:mod:`src.domain.region_text_watermark`):
the mark it last *saw* and the one the last vote covered. A newer mark is noted first; one that has
stayed the same for ``SETTLE_S`` while no item waits for the region stage starts
``region_text_vote``. The row is written when the mark changes and when a vote ends, never per
reading. A vote started by hand (``POST region_text/vote``) also advances the covered mark.

The job is the singleton of its exclusive group per project: a start while one is live answers
``job_busy`` and waits for the next tick, and the idempotency key carries the mark and the hour, so
a message delivered twice starts one job and a failed vote is tried again in a later hour.
"""

from __future__ import annotations

import datetime as dt

from src.config.advisory_locks import REGION_TEXT_VOTE_SWEEP
from src.db.repos import vote_results
from src.db.repos.records import get_project_state, modify_project_state
from src.db.session import async_session_factory, project_tx
from src.domain.region_text_watermark import Step, decide, with_mark
from src.services.curation.region_text_vote import WATERMARK_KEY
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


KIND = 'region_text_vote'
TASK = 'op.periodic.region_text_vote'


async def tick(*, now: dt.datetime | None = None) -> TickReport:
    at = now or dt.datetime.now(dt.UTC)

    async def one(project: TickProject) -> None:
        async with async_session_factory()() as session, project_tx(session, project.id):
            current = await vote_results.readings_mark(session, project.id)
            state = await get_project_state(session, project.id, WATERMARK_KEY)
            value = None if state is None else state.value
            updated_at = None if state is None else state.updated_at
            pending = await vote_results.region_work_pending(session, project.id)
            step = decide(value, updated_at, current, pending=pending, now=at)
            if step is Step.OBSERVE:
                await modify_project_state(
                    session, project.id, WATERMARK_KEY, lambda old: with_mark(old, 'seen', current)
                )
        if step is Step.START:
            key = f'{KIND}:{project.slug}:{current[0]}:{current[1]}:{at:%Y%m%d%H}'
            await start_job_or_busy(project.id, KIND, key)

    return await for_each_project(REGION_TEXT_VOTE_SWEEP, one, task=TASK)
