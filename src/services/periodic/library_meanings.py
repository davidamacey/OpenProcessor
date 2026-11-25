"""``op.periodic.library_meanings``: the daily meanings build, at 01:30 (UTC) from the beat.

Each library project that has photos waiting on the ``meanings`` ledger, or no document yet and a model the
shipped set can be scored for, gets one ``library_meanings_build`` job; a library whose model has nothing to
score with gets none (the status says off). The idempotency key carries the date, so a message delivered
twice starts one job, and a project with a build in flight waits for the next night.
"""

from __future__ import annotations

import datetime as dt

from src.config.advisory_locks import LIBRARY_MEANINGS_BUILD
from src.db.session import async_session_factory
from src.services.library.meanings.build import JOB_KIND, wants_run
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


TASK = 'op.periodic.library_meanings'


async def tick(now: dt.datetime | None = None) -> TickReport:
    day = (dt.datetime.now(dt.UTC) if now is None else now).date().isoformat()

    async def one(project: TickProject) -> None:
        if project.record.kind != 'library':
            return
        async with async_session_factory()() as session:
            if not await wants_run(session, project.id):
                return
        await start_job_or_busy(project.id, JOB_KIND, f'library_meanings:{project.slug}:{day}')

    return await for_each_project(LIBRARY_MEANINGS_BUILD, one, task=TASK)
