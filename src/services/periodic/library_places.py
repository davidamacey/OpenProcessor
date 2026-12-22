"""``op.periodic.library_places``: start the place job where photos wait for a place, and the location purge
where stored positions may be finer than the policy.

A project of either kind whose tightened ``location_policy`` has no purge recorded for it
(:func:`src.domain.location_policy.purge_due`: the policy was saved while a backfill ran, or a walk was
interrupted by another settings write) gets the ``source_backfill`` job with its ``location_purge`` step. A
running backfill refuses the start and a later tick asks again; the idempotency key holds the settings revision and
the hour, so a purge that fails is not started over and over.

Every writer of an effective position opens a ``pending`` ``geocoder`` ledger row in its own
transaction; this tick finds each library project with such a row (one ``LIMIT 1`` probe on
``ix_analysis_ledger_open``) and starts ``library_places`` there, once a data set is loaded (with
none the job could only end at once). A project with a place job in flight waits for the next tick;
the idempotency key carries the time slot, so a message delivered twice starts one job.
"""

from __future__ import annotations

import time

from src.config.advisory_locks import LIBRARY_PLACES
from src.db.repos import library_places as repo, settings as settings_repo
from src.db.session import async_session_factory, project_tx
from src.domain.location_policy import purge_due
from src.services.library.settings import row_values
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


SLOT_S = 30
PURGE_KEY_S = 3600
TASK = 'op.periodic.library_places'


async def _start_due_purge(project: TickProject, hour: int) -> None:
    async with async_session_factory()() as session, project_tx(session, project.id):
        row = await settings_repo.get_settings(session, project.id)
    if row is None or not purge_due(row.location_policy, row_values(row).location_purged_policy):
        return
    await start_job_or_busy(
        project.id,
        'source_backfill',
        f'location_purge:{project.slug}:{row.revision}:{hour}',
        params={'steps': ['location_purge']},
    )


async def tick(now: float | None = None) -> TickReport:
    at = time.time() if now is None else now
    slot = int(at // SLOT_S)

    async def one(project: TickProject) -> None:
        await _start_due_purge(project, int(at // PURGE_KEY_S))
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
