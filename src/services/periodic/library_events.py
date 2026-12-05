"""``op.periodic.library_events``: start the events job where photos wait for it.

Every photo with no closed ``events`` ledger row of the current analyser is waiting (a new photo has
no row); this tick finds each library project with one (a ``LIMIT 1`` probe of the work list) and
starts ``library_events_build`` with the scope ``incremental``. A project with an events job in
flight waits for the next tick; the idempotency key carries the time slot, so a message delivered
twice starts one job.
"""

from __future__ import annotations

import time

from src.config.advisory_locks import LIBRARY_EVENTS
from src.db.session import async_session_factory, project_tx
from src.services.library import events
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


SLOT_S = 300
TASK = 'op.periodic.library_events'


async def tick(now: float | None = None) -> TickReport:
    slot = int((time.time() if now is None else now) // SLOT_S)

    async def one(project: TickProject) -> None:
        if project.record.kind != 'library':
            return
        async with async_session_factory()() as session, project_tx(session, project.id):
            analyser_id, _rule = await events.current_analyser(session, project.id)
            waiting = await events.photos_waiting(session, project.id, analyser_id, 1)
        if waiting:
            await start_job_or_busy(
                project.id,
                'library_events_build',
                f'library_events:{project.slug}:{slot}',
                params={'scope': 'incremental'},
            )

    return await for_each_project(LIBRARY_EVENTS, one, task=TASK)
