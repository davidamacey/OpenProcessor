"""``op.periodic.library_calendar``: start the calendar sync of each connected account, every 15 minutes.

For each library project (under advisory lock ``LIBRARY_CALENDAR_SYNC``) every active Google account that
holds a secret and has a calendar switched on gets one ``library_calendar_sync`` job; the idempotency key
carries the tick's time slot, so a message delivered twice starts one job, and the job's exclusive scope
(``account_id``) keeps one running per account when a person's "sync now" is already in flight.
"""

from __future__ import annotations

import time

from src.config.advisory_locks import LIBRARY_CALENDAR_SYNC
from src.db.repos import library_calendar as repo
from src.db.session import async_session_factory, project_tx
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


INTERVAL_S = 15 * 60
TASK = 'op.periodic.library_calendar'


async def tick(now: float | None = None) -> TickReport:
    slot = int((time.time() if now is None else now) // INTERVAL_S)

    async def one(project: TickProject) -> None:
        if project.record.kind != 'library':
            return
        async with async_session_factory()() as session, project_tx(session, project.id):
            due = await repo.syncable_account_ids(session, project.id)
        for account_id in due:
            await start_job_or_busy(
                project.id,
                'library_calendar_sync',
                f'library_calendar_sync:{account_id}:{slot}',
                params={'account_id': str(account_id)},
            )

    return await for_each_project(LIBRARY_CALENDAR_SYNC, one, task=TASK)
