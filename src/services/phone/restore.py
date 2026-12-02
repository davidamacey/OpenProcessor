"""The phones' part of a restore: the one function chapter 11's restore step 6 calls.

Chapter 11 restores a dump into a new database of the same cluster and swaps it in, so the transaction
counter keeps running; a restore into another cluster can carry ids above the new counter. Either way the
restored library is not the one any phone acked, so every phone must clear its store once and sync again
(chapter 16 INTERFACE fact 6, section 5 item 4). In the restore's own transaction, over every library:

- ``phone_sync_marks.sync_xid`` at or above ``settled`` becomes ``settled`` (the rule step 6 applies to
  ``photos.added_xid``), so every mark is below the next stream's horizon and is read;
- every checkpoint goes to ``(0, 0, 0)``, below every floor;
- every library's floor becomes ``settled``.

The next stream of each device then answers ``sync.reset.v1`` (reason ``pruned``) and drops its
checkpoints; the stream after that starts from the beginning, completes at a horizon above ``settled``,
and is never a reset again. The call in ``src/services/backup/post_restore.py`` is added at the join of
chapters 11 and 16.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import phone_sync


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


async def settle_phone_sync(session: AsyncSession, settled: int) -> None:
    """Settle the phone sync after a restore. ``session`` is inside the restore's transaction, which
    sees every library; ``settled`` is the value step 6 settles every ``xid8`` column to
    (``pg_snapshot_xmin(pg_current_snapshot())``)."""
    await phone_sync.settle_after_restore(session, settled)


__all__ = ['settle_phone_sync']
