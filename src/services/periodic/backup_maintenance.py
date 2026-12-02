"""``op.periodic.backup_maintenance``: send the restore's executor again when its journal has stopped moving.

Chapter 11, ``INTERFACE.md`` section 5 and card L-RS step 6. The one beat tick that runs while the install is in
maintenance (``tick_held`` names it). A journal untouched for ``EXECUTOR_STALL_S`` means the executor is gone (its
worker was killed, or the message was lost) or stopped after its tries: ``op.backup.swap`` is sent again and carries
on from the journal's step. An executor that still runs re-writes its journal while it waits, and a second one sent
during a long step answers ``busy`` on the session lock, so a nudge never runs two. Reads only the maintenance file:
no database, which may be the one being swapped.
"""

from __future__ import annotations

import datetime as dt
from typing import Final

from src.clients import task_queue
from src.core.logging import get_logger
from src.domain import backup_policy as policy
from src.domain.maintenance import BACKUP_MAINTENANCE_TICK
from src.services.backup import swap
from src.utils import maintenance_state


logger = get_logger(__name__)

TASK: Final = f'op.periodic.{BACKUP_MAINTENANCE_TICK}'


def stalled(updated_at: str, now: dt.datetime) -> bool:
    """Whether a journal written at ``updated_at`` has not moved for ``EXECUTOR_STALL_S``."""
    return (now - dt.datetime.fromisoformat(updated_at)).total_seconds() >= policy.EXECUTOR_STALL_S


async def tick(now: dt.datetime | None = None) -> bool:
    """Send the executor again when a restore's journal has stalled; whether it was sent.

    Raises:
        MaintenanceUnreadableError: the maintenance file cannot be read (nothing is sent).
    """
    held = maintenance_state.load(maintenance_state.state_path())
    if held is None or held.journal is None:
        return False
    at = dt.datetime.now(dt.UTC) if now is None else now
    if not stalled(held.journal.updated_at, at):
        return False
    task_queue.enqueue(swap.SWAP_TASK, job_id=held.journal.run_id)
    logger.warning(
        'restore_executor_sent_again', run_id=held.journal.run_id, step=held.journal.step
    )
    return True
