"""Step 6 of the restore: the one transaction in the restored database, right after the two renames.

The restored database is a copy of another moment, possibly of another cluster (chapter 11, ``INTERFACE.md``
fact 4 and section 6, "Restore" step 6):

- ``events`` is emptied, as every restore did before: its ``xid`` cursors belong to the cluster that wrote them.
- ``photos.added_xid`` and ``claims.added_xid`` at or above ``pg_snapshot_xmin(pg_current_snapshot())`` are
  settled to it, so the rule windows of chapter 9 (which read below that horizon) meet the restored rows instead of
  waiting for ids this cluster has not assigned. ``automation_cursors.after_xid`` is left alone: a cursor ahead
  of the cluster restarts from the start by chapter 9's own rule (``automation_runs.read_cursor``). ``events.xid``
  is gone with the truncate. Those are the four ``xid8`` columns of the schema.
- The phones' sync (chapter 16, ``services/phone/restore.py``): marks, checkpoints and floors move to the same
  horizon, so every phone resets once and syncs the restored library again.
- Every session ends (``revoked_reason`` ``restore``), so everyone signs in again, and every job key is revoked; one
  ``session_revoked`` audit row holds the count (chapter 13, ``restore_accounts.end_sessions``).
- Every restored ``running`` or ``cancelling`` job belongs to a worker of the other moment: its lease ends now and
  the reaper's rule a (``jobs_reaper.lose_expired``) makes it ``interrupted`` (or ``cancelled``), so a late write
  fenced by its lease changes nothing.
- The GPU cards those jobs held are released in the same transaction (``gpu_arbiter.release_dead_holders``): the
  periodic arbiter task is opt-in, and a reservation left behind makes the next training run fail with
  ``CardHeldError``. A reservation of a job that is not running is deleted, so running the step again frees nothing more.
- The restore's own row (written into the restore database by the prepare) is closed with the database kept from
  before (``detail.kept_database``), the size restored (``detail.size_bytes``, the estimate of the next restore) and
  the catalog's row estimates then (``detail.restored_counts``: undoing the restore says what it would lose).

The caller (``swap.py``) opens the session as the superuser on the restored database and commits; a failure rolls
the whole step back, and the executor runs it again. Running it twice changes nothing more than running it once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import backup_runs as runs_repo, gpu_arbiter, jobs_reaper, share_links
from src.services.backup.restore_accounts import end_sessions
from src.services.phone.restore import settle_phone_sync


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.orm import Session


class PostRestoreError(RuntimeError):
    """The restored database cannot be finished as it is: the message names what is missing."""


@dataclass(frozen=True)
class KeptFacts:
    """The database kept from before the restore, and the size of the one restored."""

    name: str
    size_bytes: int
    created_at: str
    restored_size_bytes: int


@dataclass(frozen=True)
class Settled:
    settled_xid: str
    photos: int
    claims: int
    stopped_jobs: int


def settle(session: Session, run_id: uuid.UUID, kept: KeptFacts) -> Settled:
    """Step 6 inside the caller's transaction.

    Raises:
        PostRestoreError: the restored database holds no restore row ``run_id`` to close.
    """
    settled = runs_repo.settled_xid(session)
    runs_repo.truncate_events(session)
    runs_repo.delete_dumping_runs(session)
    photos, claims = runs_repo.settle_added_xids(session, settled)
    settle_phone_sync(session, settled)
    share_links.delete_all_sessions_sync(session)
    end_sessions(session, run_id)
    runs_repo.expire_live_leases(session)
    stopped = 0
    while True:
        moved = jobs_reaper.lose_expired(session)
        stopped += len(moved)
        if len(moved) < jobs_reaper.BATCH:
            break
    gpu_arbiter.release_dead_holders(session)
    detail = {
        'kept_database': {
            'name': kept.name,
            'size_bytes': kept.size_bytes,
            'created_at': kept.created_at,
        },
        'size_bytes': kept.restored_size_bytes,
        'restored_counts': runs_repo.table_estimates_now(session),
    }
    if not runs_repo.finish_restore(session, run_id, detail):
        raise PostRestoreError(f'the restored database holds no row for the restore {run_id}')
    return Settled(settled_xid=settled, photos=photos, claims=claims, stopped_jobs=stopped)
