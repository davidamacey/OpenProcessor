"""``op.periodic.library_person_assign``: start the assignment of new faces where photos wait.

G0b writes a ``pending`` ``face_grouping`` ledger row for every photo a library ingests; this tick
finds each library project with such a row (one ``LIMIT 1`` probe on ``ix_analysis_ledger_open``)
and starts ``library_people_assign`` there. The job does the work; a project with a people job in
flight answers ``job_busy`` and waits for the next tick. The idempotency key carries the time slot,
so a message delivered twice starts one job.
"""

from __future__ import annotations

import asyncio
import time

from sqlalchemy.exc import SQLAlchemyError

from src.config.advisory_locks import LIBRARY_PERSON_ASSIGN
from src.core.exceptions import RequestRejectedError
from src.db.repos import person_faces
from src.db.session import async_session_factory, project_tx
from src.services.periodic.runner import (
    PeriodicTickError,
    TickReport,
    read_tick_projects,
    start_job_or_busy,
    tick_lock,
)


ASSIGN_SLOT_S = 15
TASK = 'op.periodic.library_person_assign'


async def tick(*, now: float | None = None) -> TickReport:
    slot = int((now if now is not None else time.time()) // ASSIGN_SLOT_S)
    report = TickReport()
    async with tick_lock(LIBRARY_PERSON_ASSIGN, 0) as held:
        if not held:
            return report
        for project in await asyncio.to_thread(read_tick_projects):
            if project.record.kind != 'library':
                continue
            try:
                async with async_session_factory()() as session, project_tx(session, project.id):
                    waiting = await person_faces.pending_photos(
                        session, project.id, after=0, limit=1
                    )
                if not waiting:
                    continue
                key = f'library_people_assign:{project.id}:{slot}'
                if await start_job_or_busy(project.id, 'library_people_assign', key):
                    report.done.append(project.slug)
                else:
                    report.skipped_busy.append(project.slug)
            except (SQLAlchemyError, RequestRejectedError, OSError) as exc:
                report.failed[project.slug] = f'{type(exc).__name__}: {exc}'
    if report.failed:
        raise PeriodicTickError(f'{TASK}: {report.failed}')
    return report
