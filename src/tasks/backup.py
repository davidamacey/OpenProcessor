"""The backup job registrations, and the restore's executor: thin over ``services/backup``."""

from __future__ import annotations

import functools

from src.config.database import DatabaseSettings
from src.core.logging import get_logger
from src.domain.maintenance import BACKUP_MAINTENANCE_TICK
from src.services.backup import finish, restore, retention, runs, swap, verify
from src.services.periodic import backup_maintenance
from src.services.periodic.runner import run_periodic
from src.tasks.app import app
from src.tasks.runtime.register import register_job


register_job('backup_run', runs.run_backup_job)
register_job('backup_prune', retention.run_prune_job)
register_job('backup_verify', verify.run_verify_job)
register_job('backup_restore', restore.run_restore_job)
register_job('backup_restore_finish', finish.run_finish_job)

logger = get_logger(__name__)

SWAP_HOURS = 10
"""Above the longest step (the files' restore, ``restore_files.FILES_TIMEOUT_S``) plus the quiesce and the reconcile;
a killed executor carries on from its journal when the stall tick sends it again."""


@app.task(
    name=swap.SWAP_TASK,
    shared=False,
    acks_late=True,
    soft_time_limit=SWAP_HOURS * 3600,
    time_limit=SWAP_HOURS * 3600 + 900,
    ignore_result=True,
)
def swap_databases(run_id: str) -> None:
    """``op.backup.swap``: carry the restore the maintenance file names to its end. The journal is the truth, so a
    second delivery answers ``busy`` or finds nothing to do. With no journal, the stall tick sent ``run_id`` because
    that restore's prepare died: it is taken back here, where the superuser's password is."""
    settings = DatabaseSettings.from_env()
    remove = functools.partial(restore.remove_dead_prepare, settings, run_id)
    requeue = functools.partial(swap.requeue_drained_live, settings)
    if restore.take_back_dead_prepare(run_id, remove, requeue):
        return
    outcome = swap.run(swap.swap_deps(settings))
    logger.info('restore_executor_ended', run_id=run_id, outcome=outcome)


@app.task(
    name=backup_maintenance.TASK,
    shared=False,
    soft_time_limit=120,
    time_limit=150,
    ignore_result=True,
)
def backup_maintenance_tick() -> None:
    """Send the restore's executor again when its journal has stalled (runs during maintenance)."""
    run_periodic(BACKUP_MAINTENANCE_TICK, backup_maintenance.tick())
