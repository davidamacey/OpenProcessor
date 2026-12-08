"""``op.periodic.identity_text_purge``: purge the plate text of a library whose effective mode is ``off``.

A library's mode turns ``off`` in two ways. The policy route queues the purge in the same request
(:func:`src.services.curation.identity_text_policy.change_policy`). A flip of the deployment ceiling
(``OP_IDENTITY_TEXT_MAX_MODE``) followed by an API restart has no request, so this tick finds the libraries
whose effective mode is ``off`` and that still hold readings and starts the same ``identity_text_purge`` job for
each (:func:`~src.services.periodic.runner.start_job_or_busy`), at most :data:`MAX_STARTS_PER_TICK` per tick.
It also starts the purge for a library whose route start answered ``job_busy`` (a re-read or a vote was running).

The question asked of each library is :func:`src.db.repos.identity_text_purge.readings_left`, two index-led
existence reads (the readings and the text-search copy, the stores a library's readings pass through),
not the purge's full dry-run count: that count rebuilds the search document of every photo to compare it, which
a tick every ten minutes cannot afford on a library of millions. The job itself counts every store, search
documents included, before and after each chunk. A workspace is never started here: it needs an active region
profile that marks identity text, which only its owner sets, so its purge stays the command's.

The job is the singleton of its project (the exclusive group ``region_text_write``): a start while one is live
answers ``job_busy`` and waits for the next tick, and the idempotency key carries the project and the hour, so a
message delivered twice starts one job and a failed purge is tried again in a later hour.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from src.config.advisory_locks import IDENTITY_TEXT_PURGE_SWEEP
from src.db.repos import identity_text_purge as rows
from src.db.session import async_session_factory, project_tx
from src.services.curation.identity_text_mode import project_mode
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

KIND = 'identity_text_purge'
TASK = 'op.periodic.identity_text_purge'
SLOT_S = 60 * 60
"""The idempotency slot: a start twice within the hour is one job, a failed run is tried again in the next."""
MAX_STARTS_PER_TICK = 4
"""The purges one tick starts. Each walks its whole library in chunks on the library queue, so a deployment
that flips its ceiling with many libraries meets them over several ticks instead of queueing them all at once."""


async def needs_purge(session: AsyncSession, project: TickProject) -> bool:
    """Whether the project is a library whose effective mode is ``off`` and that still holds a reading."""
    if project.record.kind != 'library':
        return False
    async with project_tx(session, project.id):
        if await project_mode(session, project.id) != 'off':
            return False
        return any((await rows.readings_left(session, project.id)).values())


async def tick(*, now: float | None = None) -> TickReport:
    slot = int((time.time() if now is None else now) // SLOT_S)
    started = 0

    async def one(project: TickProject) -> None:
        nonlocal started
        if started >= MAX_STARTS_PER_TICK:
            return
        async with async_session_factory()() as session:
            wanted = await needs_purge(session, project)
        if wanted and await start_job_or_busy(project.id, KIND, f'{KIND}:{project.slug}:{slot}'):
            started += 1

    return await for_each_project(IDENTITY_TEXT_PURGE_SWEEP, one, task=TASK)
