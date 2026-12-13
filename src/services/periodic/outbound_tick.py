"""``op.periodic.outbound_sweep``: once a day, start the sweep of each library's burned copies (plan 15 section 4.10).

The sweep (:mod:`src.services.privacy.outbound_sweep`) removes the copies of an older privacy revision, the ones not
served for a while and the failed ones. A privacy change that moves an action starts it at once; this tick covers a
library whose change could not start it and the copies that age out. The idempotency key carries the day, so a message
delivered twice starts one job; a library whose sweep is still running is left to it.
"""

from __future__ import annotations

import time
from typing import Final

from src.config.advisory_locks import OUTBOUND_SWEEP
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)
from src.services.privacy.outbound_sweep import JOB_KIND


TASK: Final = 'op.periodic.outbound_sweep'
SLOT_S: Final = 24 * 60 * 60


async def tick(*, now: float | None = None) -> TickReport:
    slot = int((time.time() if now is None else now) // SLOT_S)

    async def one(project: TickProject) -> None:
        if project.record.kind == 'library':
            await start_job_or_busy(project.id, JOB_KIND, f'{JOB_KIND}:{project.slug}:{slot}')

    return await for_each_project(OUTBOUND_SWEEP, one, task=TASK)
