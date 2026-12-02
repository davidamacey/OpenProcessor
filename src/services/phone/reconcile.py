"""``op.periodic.phone_marks_reconcile``: the daily backstop of the marking triggers (S11).

Per library that has an enabled hide-level rule (advisory lock ``PHONE_MARKS_RECONCILE``), the tick
starts ``phone_marks_rule`` in mode ``reconcile``, which marks every photo such a rule covers now. A table
the view rules read that no trigger watches (``src/db/phone_marks.READ_TIME_ONLY``, named and reasoned by
the guard test ``tests/phone/test_marks_cover_view_tables.py``) can then leave a phone stale for at most a
day; the feed still applies every rule at read, so nothing hidden is sent meanwhile. The idempotency key
carries the day, so a message delivered twice starts one job.
"""

from __future__ import annotations

import time
from typing import Final

from src.config.advisory_locks import PHONE_MARKS_RECONCILE
from src.db.repos import phone_sync
from src.db.session import async_session_factory, project_tx
from src.domain.library_visibility import VIEW_LEVELS
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)
from src.services.phone.marks_job import KIND, MODE_RECONCILE


TASK: Final = 'op.periodic.phone_marks_reconcile'
SLOT_S: Final = 24 * 60 * 60


async def tick(now: float | None = None) -> TickReport:
    day = int((time.time() if now is None else now) // SLOT_S)

    async def one(project: TickProject) -> None:
        if project.record.kind != phone_sync.LIBRARY:
            return
        async with async_session_factory()() as session, project_tx(session, project.id):
            hiding = await phone_sync.has_hide_rule(session, project.id, sorted(VIEW_LEVELS))
        if hiding:
            await start_job_or_busy(
                project.id,
                KIND,
                f'{KIND}:reconcile:{project.slug}:{day}',
                params={'mode': MODE_RECONCILE},
            )

    return await for_each_project(PHONE_MARKS_RECONCILE, one, task=TASK)


__all__ = ['SLOT_S', 'TASK', 'tick']
