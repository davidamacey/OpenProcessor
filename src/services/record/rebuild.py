"""``fold.rebuild``: refold every item of a project from the record and write the rows that differ (15a 4.1).

The state tables are derived. A rebuild walks ``items`` in keyset chunks of ``item_key`` and, per chunk
and in one transaction, locks the chunk's photos (rank 5 of the lock order, 15a section 7) and then its
items (rank 6, taken by :func:`src.services.record.apply.apply`), loads the inputs, folds them and
stores the state through :func:`src.db.repos.state.store_states`. That writer only writes a row that
differs and deletes the state of an item the fold left without identity, so a rebuild over a state that is
right writes nothing, and ``items.geometry_seq`` and ``region_seq`` (record data) are never touched.

Every chunk is its own transaction: no session is held between chunks and no call leaves the database.
The job ``fold_rebuild`` (:func:`run`) is one per project (``exclusive_group``); it checkpoints the last key
after each chunk, and a new slice, a pause, a cancel or a retry resumes above it. It runs in slices
(``slice_s`` of its kind), so the time limit of a delivery does not bound the size of a project.

A chunk takes whole photos (an item's rank depends on its siblings), so a photo that straddles a chunk
boundary is folded again by the next chunk, which writes nothing for it.

A finished job reports how many items are left ``class_unresolved``. It also recounts every person's
photos from ``face_state`` (ruling K4,
:func:`src.db.repos.gallery_state.rebuild_person_counts`): a count is derived like the rows above.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import class_former_names
from src.db.repos.gallery_state import rebuild_person_counts
from src.db.repos.items import item_keys_after, photo_keys_of_items
from src.db.repos.photo_locks import lock_photos
from src.db.repos.state import count_unresolved
from src.services.record.apply import apply
from src.services.record.context import fold_context
from src.tasks.runtime.context import JobResult, Paused, Yield


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable
    from contextlib import AbstractAsyncContextManager

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.record.apply import FoldContext
    from src.tasks.runtime.context import JobContext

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
    through_key: int | None = None,
    stop: Callable[[], bool] = lambda: False,
    on_chunk: Callable[[RebuildOutcome], Awaitable[None]] | None = None,
) -> RebuildOutcome:
    """Refold the items above ``after_key`` (and up to ``through_key`` inclusive, when given) and write
    the state rows that differ.

    ``after_key`` and ``through_key`` bound a key range, so several processes can each walk a part of
    the project. A photo that straddles two ranges is folded by both; the photo lock serialises them
    and the second writes nothing.

    ``stop`` is asked before each chunk (a pause, a cancel or a due slice ends it there); ``on_chunk`` gets the
    running outcome after each committed chunk (the job's checkpoint and progress).
    """
    written = seen = 0
    last = after_key
    while not stop():
        async with open_session() as session:
            keys = await item_keys_after(session, last, CHUNK_ITEMS, through_key)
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


STAGE: Final = 'rebuilding state'


async def run(ctx: JobContext) -> JobResult | Paused | Yield:
    """The body of job kind ``fold_rebuild``: refold every item above the checkpoint, pausable and
    sliced: once the kind's ``slice_s`` passed it yields at a chunk boundary and is queued again.

    A finished walk marks the repaired class names it read
    (:mod:`src.services.periodic.class_rename_repair`): the ones waiting when the walk began, which
    the checkpoint carries. A checkpoint without them was written by a process that does not know
    them, so a walk with names waiting starts over.

    The context is built once, from the project's active profile; a project without one refuses the job
    with the error that names it (fail closed).
    """
    project = ctx.project_id
    if project is None:
        raise ValueError('fold_rebuild runs for one project')
    saved: dict[str, Any] = dict(ctx.resume_from or {})
    async with ctx.session() as session:
        context = await fold_context(session, project)
        waiting = await class_former_names.unrebuilt_repairs(session, project)
    if waiting and 'repair_names' not in saved:
        saved = {}
    carried = saved.get('repair_names', []) if saved else waiting
    names = [(int(class_id), str(key)) for class_id, key in carried]
    before_rows, before_seen = int(saved.get('rows_written', 0)), int(saved.get('items_seen', 0))

    async def note(outcome: RebuildOutcome) -> None:
        counters = {
            'rows_written': before_rows + outcome.rows_written,
            'items_seen': before_seen + outcome.items_seen,
        }
        await ctx.checkpoint({'after': outcome.last_key, 'repair_names': names, **counters})
        await ctx.progress(counters['items_seen'], None, STAGE, counters)

    outcome = await rebuild_states(
        ctx.session,
        project,
        context,
        after_key=int(saved.get('after', 0)),
        stop=lambda: ctx.cancelled() or ctx.paused() or ctx.slice_due(),
        on_chunk=note,
    )
    counters = {
        'rows_written': before_rows + outcome.rows_written,
        'items_seen': before_seen + outcome.items_seen,
    }
    if ctx.cancelled():
        return JobResult({'cancelled': True, **counters})
    if not outcome.finished:
        return Paused() if ctx.paused() else Yield()
    async with ctx.session() as session:
        await rebuild_person_counts(session, project)
        counters['class_unresolved'] = await count_unresolved(session, project)
        await class_former_names.mark_rebuilt(session, project, names)
    return JobResult(counters)
