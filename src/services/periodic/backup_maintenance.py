"""``op.periodic.backup_maintenance``: send the restore's executor when a restore has stopped moving.

Chapter 11, ``INTERFACE.md`` section 5 and card L-RS step 6. The one beat tick that runs while the install is in
maintenance (``tick_held`` names it).

- **With a journal**: a journal untouched for ``EXECUTOR_STALL_S`` means the executor is gone (its worker was killed,
  or the message was lost) or stopped after its tries: ``op.backup.swap`` is sent again and carries on from the
  journal's step. An executor that still runs re-writes its journal while it waits, and a second one sent during a long
  step answers ``busy`` on the session lock, so a nudge never runs two. Only the maintenance file is read: the database
  may be the one being swapped.
- **Without a journal** no swap has started, so the live database can be read: a prepare whose job no longer holds its
  lease (killed by a power cut or for memory) would leave the library read-only for ever. ``op.backup.swap`` is sent,
  and the executor drops the half-made copy and ends maintenance (``restore.take_back_dead_prepare``); this worker has
  no superuser password. An offline restore has no job row and is left to its command.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Final

from src.clients import task_queue
from src.core.logging import get_logger
from src.db.repos import jobs as jobs_repo
from src.db.session import async_session_factory, deployment_tx
from src.domain import backup_policy as policy, job_states
from src.domain.maintenance import BACKUP_MAINTENANCE_TICK, REASON_RESTORE
from src.domain.wire_ids import parse_dashed
from src.services.backup import swap
from src.utils import maintenance_state


if TYPE_CHECKING:
    from src.db.repos.jobs import JobRow
    from src.domain.maintenance import MaintenanceMode


logger = get_logger(__name__)

TASK: Final = f'op.periodic.{BACKUP_MAINTENANCE_TICK}'
_REASON = 'restore: the job of a prepare that wrote no journal'


def stalled(updated_at: str, now: dt.datetime) -> bool:
    """Whether a journal written at ``updated_at`` has not moved for ``EXECUTOR_STALL_S``."""
    return (now - dt.datetime.fromisoformat(updated_at)).total_seconds() >= policy.EXECUTOR_STALL_S


async def _job(run_id: uuid.UUID) -> JobRow | None:
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        return await session.run_sync(lambda sync: jobs_repo.get(sync, run_id))


def _lease_held(job: JobRow, now: dt.datetime) -> bool:
    """Whether a worker still runs the job."""
    return (
        job.status in (job_states.RUNNING, job_states.CANCELLING)
        and job.lease_expires_at is not None
        and job.lease_expires_at > now
    )


async def _prepare_died(state: MaintenanceMode, now: dt.datetime) -> bool:
    """Whether a restore's maintenance with no journal belongs to a job that no worker runs any more."""
    run_id = parse_dashed(state.run_id or '')
    if state.level == 'off' or state.reason != REASON_RESTORE or run_id is None:
        return False
    job = await _job(run_id)
    return job is not None and not _lease_held(job, now)


async def tick(now: dt.datetime | None = None) -> bool:
    """Send the executor when a restore has stopped moving; whether it was sent.

    Raises:
        MaintenanceUnreadableError: the maintenance file cannot be read (nothing is sent).
    """
    held = maintenance_state.load(maintenance_state.state_path())
    if held is None:
        return False
    at = dt.datetime.now(dt.UTC) if now is None else now
    if held.journal is None:
        run_id = held.state.run_id
        if run_id is None or not await _prepare_died(held.state, at):
            return False
        task_queue.enqueue(swap.SWAP_TASK, job_id=run_id)
        logger.warning('restore_prepare_died', run_id=run_id)
        return True
    if not stalled(held.journal.updated_at, at):
        return False
    task_queue.enqueue(swap.SWAP_TASK, job_id=held.journal.run_id)
    logger.warning(
        'restore_executor_sent_again', run_id=held.journal.run_id, step=held.journal.step
    )
    return True
