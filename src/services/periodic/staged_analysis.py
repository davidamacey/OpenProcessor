"""``op.periodic.staged_analysis``: start the follow-up of a staged ingest where analysis is still pending.

The end of an ingest batch asks for the follow-up itself (:func:`~src.services.curation.staged_followup.after_batch`);
this tick is the safety net for what that left behind (a start that failed, a backlog above one job, photos stored
while a reprocess was live). It visits every library under the project's advisory lock and starts at most ``cap``
jobs per tick: a project with nothing pending, or with a reprocess already live, starts nothing and does not use the cap.
The idempotency key is the batch's (project and hour), so a tick and a batch of the same hour share one job.
"""

from __future__ import annotations

import datetime as dt
from typing import Final

from src.config.advisory_locks import STAGED_ANALYSIS_SWEEP
from src.services.curation import staged_followup
from src.services.periodic.runner import BEAT_REQUESTER, TickProject, TickReport, for_each_project


TASK: Final = 'op.periodic.staged_analysis'
PROJECTS_PER_TICK: Final = 4


async def tick(*, now: dt.datetime | None = None, cap: int = PROJECTS_PER_TICK) -> TickReport:
    at = now or dt.datetime.now(dt.UTC)
    started = 0

    async def one(project: TickProject) -> None:
        nonlocal started
        if started >= cap or project.record.kind != 'library':
            return
        if await staged_followup.request(
            project.id, project.slug, now=at, requested_by=BEAT_REQUESTER
        ):
            started += 1

    return await for_each_project(STAGED_ANALYSIS_SWEEP, one, task=TASK)
