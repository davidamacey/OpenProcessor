"""``op.periodic.library_person_assign``: start the assignment of new faces where photos wait, and
the full grouping run a library needs (:mod:`src.services.library.people.chain`), and the first face
thumbnail job of a library that has faces and never finished one (:mod:`src.services.library.people.face_thumbs`), and the
first statistics snapshot and health check of a library that holds photos and has neither (:mod:`src.services.library.first_reports`).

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
from src.services.library import first_reports, settings
from src.services.library.people import chain, face_switch, face_thumbs
from src.services.periodic.runner import (
    PeriodicTickError,
    TickProject,
    TickReport,
    read_tick_projects,
    start_job_or_busy,
    tick_lock,
)


ASSIGN_SLOT_S = 15
TASK = 'op.periodic.library_person_assign'


async def has_pending(project: TickProject) -> bool:
    """Whether a photo of the project waits for its faces to be placed (one probe); never while face
    recognition is off for the library: its photos get no faces, so none is placed."""
    async with async_session_factory()() as session, project_tx(session, project.id):
        if not face_switch.faces_on(await settings.read_values(session, project.id)):
            return False
        return bool(await person_faces.pending_photos(session, project.id, after=0, limit=1))


async def tick(*, now: float | None = None) -> TickReport:
    moment = now if now is not None else time.time()
    slot = int(moment // ASSIGN_SLOT_S)
    report = TickReport()
    async with tick_lock(LIBRARY_PERSON_ASSIGN, 0) as held:
        if not held:
            return report
        for project in await asyncio.to_thread(read_tick_projects):
            if project.record.kind != 'library':
                continue
            try:
                started = False
                busy = False
                if await has_pending(project):
                    key = f'library_people_assign:{project.id}:{slot}'
                    started = await start_job_or_busy(project.id, 'library_people_assign', key)
                    busy = not started
                grouped = await chain.start_on_tick(
                    project.id,
                    project.slug,
                    moment,
                    count_growth=slot % chain.GROWTH_CHECK_SLOTS == 0,
                )
                thumbs = await face_thumbs.start_on_tick(project.id, project.slug, moment)
                firsts = (
                    slot % first_reports.FIRST_CHECK_SLOTS == 0
                    and await first_reports.start_on_tick(project.id, project.slug, moment)
                )
                if started or grouped or thumbs or firsts:
                    report.done.append(project.slug)
                elif busy:
                    report.skipped_busy.append(project.slug)
            except (SQLAlchemyError, RequestRejectedError, OSError) as exc:
                report.failed[project.slug] = f'{type(exc).__name__}: {exc}'
    if report.failed:
        raise PeriodicTickError(f'{TASK}: {report.failed}')
    return report
