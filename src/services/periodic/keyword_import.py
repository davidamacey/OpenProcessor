"""``op.periodic.keyword_import``: start the read-keyword import of a library with new photos.

A library project whose newest capture row is above the mark of the last finished
``library_keyword_import`` run (or whose capture reader changed version) gets the job; the check is
one indexed ``max`` read. The job is exclusive per project, and the idempotency key carries the
tick's slot, so a failed run is tried again in a later slot.
"""

from __future__ import annotations

import time

from src.config.advisory_locks import LIBRARY_KEYWORD_IMPORT
from src.db.session import async_session_factory, project_tx
from src.services.library.metadata import keyword_import
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


SLOT_S = 600


async def tick(now: float | None = None) -> TickReport:
    slot = int((time.time() if now is None else now) // SLOT_S)

    async def one(project: TickProject) -> None:
        if project.record.kind != 'library':
            return
        async with async_session_factory()() as session, project_tx(session, project.id):
            due = await keyword_import.has_new_photos(session, project.id)
        if due:
            await start_job_or_busy(
                project.id, keyword_import.KIND, f'keyword_import:{project.slug}:{slot}'
            )

    return await for_each_project(LIBRARY_KEYWORD_IMPORT, one, task='op.periodic.keyword_import')
