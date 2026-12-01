"""Task routes of the library backup: one consumer, the ``backup-worker`` service."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.backup.run': TaskQueues.BACKUP,
    'op.backup.prune': TaskQueues.BACKUP,
    'op.backup.verify': TaskQueues.BACKUP,
    'op.backup.restore': TaskQueues.BACKUP,
    # The restore's executor: a plain task with no job row (INTERFACE fact 6), sent by the prepare.
    'op.backup.swap': TaskQueues.BACKUP,
}
