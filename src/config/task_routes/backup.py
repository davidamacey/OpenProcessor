"""Task routes of the library backup: one consumer, the ``backup-worker`` service."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.backup.run': TaskQueues.BACKUP,
    'op.backup.prune': TaskQueues.BACKUP,
    'op.backup.verify': TaskQueues.BACKUP,
    'op.backup.restore': TaskQueues.BACKUP,
    'op.backup.restore_finish': TaskQueues.BACKUP,
    'op.backup.swap': TaskQueues.BACKUP,
    # The stall tick of the restore: the one beat tick that runs during maintenance.
    'op.periodic.backup_maintenance': TaskQueues.PERIODIC,
}

NON_JOB_TASKS: frozenset[str] = frozenset({'op.backup.swap'})
"""Routed to a job queue but run with no ``jobs`` row: the restore's executor, sent by the prepare and the stall
tick. A job row lives in the database the executor renames away, so its lease could not be kept (INTERFACE
section 6, "Restore"); the maintenance journal is its state instead."""
