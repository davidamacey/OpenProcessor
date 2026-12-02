"""The locked folder of a library: its list, and the moves in and out (chapter 13, INTERFACE section 10).

A locked photo is hidden too, so every list and count that leaves hidden photos out already leaves it out; the
folder is a list of its own (``visibility='locked'`` of :mod:`src.db.queries.library_filter.visibility`, on
``ix_photo_state_locked``) that only an unlocked session reads. A move is a photo act
(:func:`src.services.library.annotations.lock_act`): one ``locked_set`` claim per photo, recorded as operation
``locked_move`` for the undo toast and never listed. Moving out writes ``locked_set: false`` and nothing else,
so albums, people, favourites and an earlier hide are what they were.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.session import project_tx
from src.domain.account_words import locked_move_sentence
from src.domain.library_filter import LibraryFilterSpec
from src.schemas.curation.library_locked import LockedMoveAnswer, LockedPage
from src.services.accounts import locked_access
from src.services.library import annotations as photo_acts, list_pages, query


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.library_organise import LibrarySelection


async def list_page(
    session: AsyncSession, project: uuid.UUID, *, q: str | None, cursor: str | None, limit: int
) -> LockedPage:
    """One page of the folder, newest first, searched inside it by the words of ``q`` when given.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
    """
    locked_access.require_open()
    async with project_tx(session, project):
        scope = await query.library_scope(session, project)
        spec = query.ListSpec(LibraryFilterSpec(visibility='locked', text=q or None), 'taken')
        page = await list_pages.counted_tiles(session, scope, spec, cursor=cursor, limit=limit)
    until = await locked_access.extend()
    return LockedPage(
        photos=page.photos,
        next_cursor=page.next_cursor,
        elevated_until=None if until is None else until.isoformat(),
        **page.total,
    )


async def move(
    project: uuid.UUID, selection: LibrarySelection, *, into: bool, dry_run: bool
) -> LockedMoveAnswer:
    """Put the selection into the folder (``into``) or take it out; a photo already there or not there is left
    alone, a trashed photo is not moved in.

    Raises:
        FilterNotMovedError, ValueError, CursorError: a malformed selection (400).
    """
    answer = await photo_acts.run_photo_act(
        project, photo_acts.lock_act(value=into), selection, dry=dry_run
    )
    return LockedMoveAnswer(
        count=answer.n_photos,
        dry_run=answer.dry_run,
        op_id=answer.op_id,
        sentence=locked_move_sentence(answer.n_photos, into=into, dry_run=dry_run),
    )
