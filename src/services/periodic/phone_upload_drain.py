"""``op.periodic.phone_upload_drain``: start the drain of a library's phone uploads when rows are waiting and none is running.

The hook that ends a phone's upload starts the drain itself (``phone_upload_process``), so this tick is recovery, not the
main path. It covers what that start cannot: the narrow window where a drain finds no row and ends just as the hook's
start meets ``job_busy``; rows the drain held up (the engine was down, the database busy) coming due; a drain that
failed or ran out of queue wait (the reaper's rule); and rows left ``processing`` by a worker that died. Per library
(advisory lock ``PHONE_UPLOAD_DRAIN``), when a row is due or ``processing`` and no drain is live, it starts one; a start
that meets a live drain answers ``job_busy`` and is nothing. The worst wait after the rare race is the tick's own minute.

It also queues the photos the server gave up on (``processing_failed``) again once a day, each to run alone: the bytes
are here and the phone does not send them a second time, so a photo that failed for a fault since fixed is stored
without anyone asking.

It also deletes the ``failed`` rows of no device that nothing has touched for :data:`FAILED_KEPT_DAYS` days: a forgotten
phone's refusals are shown to no one (``devices.forget_device`` deletes its own at once).
"""

from __future__ import annotations

import datetime as dt
import time
from typing import Final

from src.config.advisory_locks import PHONE_UPLOAD_DRAIN
from src.db.repos import phone_sync, phone_uploads as uploads
from src.db.session import async_session_factory, project_tx
from src.domain.phone_processing import DRAIN_TICK_S
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


KIND: Final = 'phone_upload_process'
TASK: Final = 'op.periodic.phone_upload_drain'
FAILED_KEPT_DAYS: Final = 30
RETRY_GIVEN_UP_DAYS: Final = 1


async def tick(*, now: float | None = None) -> TickReport:
    at = time.time() if now is None else now
    slot = int(at // DRAIN_TICK_S)
    today = dt.datetime.fromtimestamp(at, dt.UTC)
    stale = today - dt.timedelta(days=FAILED_KEPT_DAYS)
    given_up = today - dt.timedelta(days=RETRY_GIVEN_UP_DAYS)

    async def one(project: TickProject) -> None:
        if project.record.kind != phone_sync.LIBRARY:
            return
        async with async_session_factory()() as session, project_tx(session, project.id):
            await uploads.retry_given_up(session, project.id, given_up)
            wanted = await uploads.has_open(session, project.id)
            await uploads.delete_failed_orphans(session, project.id, stale)
        if wanted:
            await start_job_or_busy(project.id, KIND, f'{KIND}:tick:{project.slug}:{slot}')

    return await for_each_project(PHONE_UPLOAD_DRAIN, one, task=TASK)


__all__ = ['FAILED_KEPT_DAYS', 'KIND', 'RETRY_GIVEN_UP_DAYS', 'TASK', 'tick']
