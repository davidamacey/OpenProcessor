"""The partition fill: summaries first, then the serving pointer (15b section 6.7).

After ``activation.activate`` has named the partition pending (from that commit every counted write
also counts it), :func:`fill_and_serve`

1. waits, bounded, until no transaction that read the activation row before it changed is still in
   flight (``sum_compact.wait_for_writers``);
2. inserts the correcting deltas of kinds 7 to 10 (the true count of every key minus what the
   ``_now`` views record: base rows are empty, so the whole count minus the deltas written since
   the pending commit) and compacts them;
3. writes every card of the partition from its base rows in one statement;
4. flips ``serving_partition_id``, a pointer change that touches no summary.

On a wait timeout the partition stays pending and nothing is flipped; a newer activation that
replaced it ends the fill as ``superseded``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.db.repos import sum_compact
from src.db.session import project_tx
from src.services.clustering import activation as activation_service


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

WAIT_TIMEOUT_S: Final = 600.0
SERVING = 'serving'
PENDING = 'pending'
SUPERSEDED = 'superseded'


async def fill_and_serve(
    factory: async_sessionmaker[AsyncSession],
    project: uuid.UUID,
    partition_id: uuid.UUID,
    *,
    timeout_s: float = WAIT_TIMEOUT_S,
) -> str:
    """Fill the pending partition's summaries and flip it to serving: ``serving``, ``pending`` (the
    wait for in-flight writers timed out) or ``superseded`` (a newer activation replaced it)."""
    async with factory() as session, project_tx(session, project):
        if not await sum_compact.wait_for_writers(session, timeout_s=timeout_s):
            return PENDING
    await sum_compact.fill_partition(factory, project, partition_id)
    await sum_compact.compact_all(factory, project)
    async with factory() as session, project_tx(session, project):
        await sum_compact.write_partition_cards(session, partition_id)
        flipped = await activation_service.flip_serving(
            session, project=project, partition_id=partition_id
        )
    return SERVING if flipped else SUPERSEDED


__all__ = ['PENDING', 'SERVING', 'SUPERSEDED', 'WAIT_TIMEOUT_S', 'fill_and_serve']
