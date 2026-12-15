"""``op.periodic.library_captions``: the hourly tick that starts a run of the photo-caption job.

A library project gets one ``library_captions`` job an hour only when :func:`~src.services.library.captions.wants_run`
says there is work: its vision endpoint runs on this host and a photo waits for a caption, or its search documents
disagree with the ``machine_captions`` switch. The idempotency key carries the hour, so a message delivered twice starts
one, and a run still live (the job's exclusive group) is left to finish. Each run is bounded, so a library with many
photos is captioned over many ticks.
"""

from __future__ import annotations

import datetime as dt
from typing import Final

from src.config.advisory_locks import LIBRARY_CAPTIONS_TICK
from src.config.job_kinds.library_meanings import CAPTIONS_JOB_KIND
from src.services.library import captions
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


TASK: Final = 'op.periodic.library_captions'
SLOT_S: Final = 60 * 60
"""The slot of the tick; the beat entry runs once an hour."""


async def tick(now: dt.datetime | None = None) -> TickReport:
    at = dt.datetime.now(dt.UTC) if now is None else now
    slot = int(at.timestamp()) // SLOT_S

    async def one(project: TickProject) -> None:
        if project.record.kind != 'library' or not await captions.wants_run(project.id):
            return
        await start_job_or_busy(
            project.id, CAPTIONS_JOB_KIND, f'library_captions:{project.slug}:{slot}'
        )

    return await for_each_project(LIBRARY_CAPTIONS_TICK, one, task=TASK)
