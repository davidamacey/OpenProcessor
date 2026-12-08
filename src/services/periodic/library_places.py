"""``op.periodic.library_places``: start the place job where photos wait for a place.

Every writer of an effective position opens a ``pending`` ``geocoder`` ledger row in its own
transaction; this tick finds each library project with such a row (one ``LIMIT 1`` probe on
``ix_analysis_ledger_open``) and starts ``library_places`` there, once a data set is loaded (with
none the job could only end at once). A project with a place job in flight waits for the next tick;
the idempotency key carries the time slot, so a message delivered twice starts one job.
"""

from __future__ import annotations

import time

from src.config.advisory_locks import LIBRARY_PLACES
from src.db.repos import library_places as repo
from src.db.session import async_session_factory, project_tx
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


SLOT_S = 30
TASK = 'op.periodic.library_places'


async def tick(now: float | None = None) -> TickReport:
    slot = int((time.time() if now is None else now) // SLOT_S)

    async def one(project: TickProject) -> None:
        if project.record.kind != 'library':
            return
        async with async_session_factory()() as session, project_tx(session, project.id):
            waiting = await repo.pending_photos(session, project.id, after=0, limit=1)
            loaded = bool(waiting) and await repo.dataset_version(session) is not None
        if loaded:
            await start_job_or_busy(
                project.id, 'library_places', f'library_places:{project.slug}:{slot}'
            )

    return await for_each_project(LIBRARY_PLACES, one, task=TASK)
