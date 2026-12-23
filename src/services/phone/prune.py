"""``op.periodic.phone_sync_prune``: drop the tombstones no phone seen within the retention still needs.

Hourly, per library (advisory lock ``PHONE_SYNC_PRUNE``), in batches of ``PRUNE_BATCH`` (S8, chapter 16
INTERFACE section 5 item 8). The cutoff is the horizon the prune reads when it runs, held back to the
lowest ack of every checkpoint that moved within ``OP_PHONE_TOMBSTONE_DAYS``: a phone seen within the
retention has acked at or above it, so it never misses a tombstone; a phone away longer finds its
checkpoint under the library's floor, which each batch that deletes raises to the cutoff (a horizon, never
a tombstone's own xid), and is reset once. A caught-up phone acked the horizon of its last stream, so it
is never under a later floor. While a restore can still be undone nothing is dropped: the undo reads there what
was erased since (``services/backup/restore_visibility.py``). The expired one-time connect codes go with the same tick.

A tick is short (``soft_time_limit`` 120 s): a library with more tombstones than :data:`BUDGET_S` allows
is finished on the next hour's tick, from where this one stopped.
"""

from __future__ import annotations

import time
import uuid
from typing import Final

from src.config import phone as settings
from src.config.advisory_locks import PHONE_SYNC_PRUNE
from src.db.repos import phone_sync
from src.db.session import async_session_factory, project_tx
from src.services.backup.targets import restore_can_be_undone
from src.services.periodic.runner import TickProject, TickReport, for_each_project


TASK: Final = 'op.periodic.phone_sync_prune'
BUDGET_S: Final = 60.0
"""Seconds of deleting per tick, across every library, below the tick's soft limit."""


async def prune_library(project: uuid.UUID, deadline: float, *, keep: bool = False) -> int:
    """Prune one library until its tombstones below the cutoff are gone or ``deadline`` (monotonic)
    passes; the tombstones deleted. ``keep``: only the connect codes go."""
    async with async_session_factory()() as session, project_tx(session, project):
        cutoff = await phone_sync.prune_cutoff(session, project, settings.tombstone_days())
        await phone_sync.expire_connect_codes(session, project)
    deleted = 0
    if keep:
        return deleted
    while time.monotonic() < deadline:
        async with async_session_factory()() as session, project_tx(session, project):
            n = await phone_sync.prune_batch(session, project, cutoff)
        deleted += n
        if n < phone_sync.PRUNE_BATCH:
            break
    return deleted


async def tick() -> TickReport:
    deadline = time.monotonic() + BUDGET_S
    keep = await restore_can_be_undone()

    async def one(project: TickProject) -> None:
        if project.record.kind == phone_sync.LIBRARY:
            await prune_library(project.id, deadline, keep=keep)

    return await for_each_project(PHONE_SYNC_PRUNE, one, task=TASK)


__all__ = ['BUDGET_S', 'TASK', 'prune_library', 'tick']
