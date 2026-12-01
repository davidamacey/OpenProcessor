"""``op.periodic.library_print_sweep``: start the print sweep where a library has an output with a file.

The probe is one ``LIMIT 1`` read on the partial index ``ix_print_outputs_file``; a library with no done
output that still has its file starts nothing. The sweep job decides which outputs are stale or superseded
(``services/library/prints/sweep.py``). A library whose sweep is still running waits for the next tick; the
idempotency key carries the time slot, so a message delivered twice starts one job.
"""

from __future__ import annotations

import time
from typing import Final

from src.config.advisory_locks import LIBRARY_PRINT_SWEEP
from src.db.repos import print_documents
from src.db.session import async_session_factory, project_tx
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


SLOT_S: Final = 600
KIND: Final = 'library_print_sweep'
TASK: Final = 'op.periodic.library_print_sweep'


async def tick(now: float | None = None) -> TickReport:
    slot = int((time.time() if now is None else now) // SLOT_S)

    async def one(project: TickProject) -> None:
        if project.record.kind != 'library':
            return
        async with async_session_factory()() as session, project_tx(session, project.id):
            waiting = await print_documents.output_files_page(session, project.id, after=0, limit=1)
        if waiting:
            await start_job_or_busy(project.id, KIND, f'{KIND}:{project.slug}:{slot}')

    return await for_each_project(LIBRARY_PRINT_SWEEP, one, task=TASK)
