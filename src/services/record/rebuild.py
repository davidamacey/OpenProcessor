"""``fold.rebuild``: refold every item of a project from the record and write the rows that differ (15a 4.1).

The state tables are derived. A rebuild walks ``items`` in keyset chunks of ``item_key`` and, per chunk
and in one transaction, locks the chunk's photos (rank 5 of the lock order, 15a section 7) and then its
items (rank 6, taken by :func:`src.services.record.apply.apply`), loads the inputs, folds them and
stores the state through :func:`src.db.repos.state.store_states`. That writer only writes a row that
differs and deletes the state of an item the fold left without identity, so a rebuild over a state that is
right writes nothing, and ``items.geometry_seq`` and ``region_seq`` (record data) are never touched.

Every chunk is its own transaction: no session is held between chunks and no call leaves the database.
A chunk takes whole photos (an item's rank depends on its siblings), so a photo that straddles a chunk
boundary is folded again by the next chunk, which writes nothing for it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.db.repos.items import item_keys_after, photo_keys_of_items
from src.db.repos.photos import lock_photos
from src.services.record.apply import apply


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable
    from contextlib import AbstractAsyncContextManager

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.record.apply import FoldContext

CHUNK_ITEMS: Final = 1000
"""Items per chunk, as the writers' chunks (15a section 7)."""

type OpenSession = Callable[[], AbstractAsyncContextManager[AsyncSession]]
"""One transaction in the project's scope (``JobContext.session``); commits on a clean exit."""


@dataclass(frozen=True)
class RebuildOutcome:
    rows_written: int
    """State rows inserted, changed or deleted over every chunk run."""
    items_seen: int
    """Item keys walked (an item of a photo that straddles two chunks is counted once)."""
    last_key: int
    """The highest ``item_key`` walked: ``after_key`` of the next call, the job's resume cursor."""
    finished: bool
    """False when ``stop`` ended the walk at a chunk boundary."""


async def rebuild_states(
    open_session: OpenSession,
    project: uuid.UUID,
    context: FoldContext,
    *,
    after_key: int = 0,
    stop: Callable[[], bool] = lambda: False,
    on_chunk: Callable[[RebuildOutcome], Awaitable[None]] | None = None,
) -> RebuildOutcome:
    """Refold the items above ``after_key`` and write the state rows that differ.

    ``stop`` is asked before each chunk (a pause or a cancel yields at a boundary); ``on_chunk`` gets the
    running outcome after each committed chunk (the job's checkpoint and progress).
    """
    written = seen = 0
    last = after_key
    while not stop():
        async with open_session() as session:
            keys = await item_keys_after(session, last, CHUNK_ITEMS)
            if not keys:
                return RebuildOutcome(written, seen, last, True)
            await lock_photos(session, await photo_keys_of_items(session, keys))
            outcome = await apply(
                session, project, item_keys=keys, context=context, photo_scope=True
            )
        written += outcome.state_rows_written
        seen += len(keys)
        last = keys[-1]
        finished = len(keys) < CHUNK_ITEMS
        if on_chunk is not None:
            await on_chunk(RebuildOutcome(written, seen, last, finished))
        if finished:
            return RebuildOutcome(written, seen, last, True)
    return RebuildOutcome(written, seen, last, False)
