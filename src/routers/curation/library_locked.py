"""Curation router sub-module: the locked folder of a library (``{L}`` is ``/library`` of a project).

``GET {L}/locked/photos`` lists the photos in the folder (and searches inside it with ``q``) for a session that
unlocked it with the PIN; ``POST {L}/locked/move_in`` puts a selection into the folder (the PIN must be set, no
unlock needed: hiding a photo must be quick) and ``POST {L}/locked/move_out`` takes one out (the folder must be
open). Thin adapters over :mod:`src.services.library.locked`. Every answer that carries a locked photo is
``Cache-Control: no-store`` and ``Vary: Cookie``: the browser must not keep a locked tile after Lock. The folder's
own state (``unlock``, ``lock``, the PIN) is under ``/account`` (:mod:`src.routers.curation.account`).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Query, Response

from src.config.project_context import current_project_id
from src.core.auth import Principal, current_principal
from src.core.db_session import DbSessionDep
from src.db.queries.item_filter import FilterNotMovedError
from src.routers.curation._common import router
from src.schemas.curation.library_locked import (
    LockedMoveAnswer,
    LockedMoveRequest,
    LockedPage,
    LockedQuery,
)
from src.services.accounts import AccountRefusalError, locked_access, pin
from src.services.curation.list_cursor import CursorError
from src.services.library import locked
from src.services.library.scope import require_library


TAG = 'Library locked folder'
LibraryGuard = Depends(require_library)
NO_STORE = {'Cache-Control': 'no-store', 'Vary': 'Cookie'}


async def _open_folder() -> None:
    """403 ``locked_folder_locked`` unless this session unlocked the folder with the PIN (a key never has)."""
    locked_access.require_open()


OpenFolder = Depends(_open_folder)


async def _pin_is_set(principal: Annotated[Principal, Depends(current_principal)]) -> None:
    """409 `pin_not_set` until the person has a PIN: photos are not locked behind a folder nobody can open."""
    if principal.user_key is None:
        raise AccountRefusalError(403, 'scope_missing')
    if not await pin.has_pin(principal.user_key):
        raise AccountRefusalError(409, 'pin_not_set')


@router.get(
    '/library/locked/photos',
    response_model=LockedPage,
    tags=[TAG],
    dependencies=[LibraryGuard, OpenFolder],
)
async def list_locked_photos(
    session: DbSessionDep, page: Annotated[LockedQuery, Query()], response: Response
) -> LockedPage:
    """The photos in the locked folder, newest first, optionally searched inside it by `q`. 403
    `locked_folder_locked` while the folder is shut."""
    response.headers.update(NO_STORE)
    try:
        answer = await locked.list_page(
            session, current_project_id(), q=page.q, cursor=page.cursor, limit=page.limit
        )
    except CursorError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return answer


@router.post(
    '/library/locked/move_in',
    response_model=LockedMoveAnswer,
    tags=[TAG],
    dependencies=[LibraryGuard, Depends(_pin_is_set)],
)
async def move_in(request: LockedMoveRequest) -> LockedMoveAnswer:
    """Put a selection into the locked folder. 409 `pin_not_set` until the person has a PIN."""
    return await _move(request, into=True)


@router.post(
    '/library/locked/move_out',
    response_model=LockedMoveAnswer,
    tags=[TAG],
    dependencies=[LibraryGuard, OpenFolder],
)
async def move_out(request: LockedMoveRequest) -> LockedMoveAnswer:
    """Take a selection out of the locked folder, back to the library with its albums and people. 403
    `locked_folder_locked` while the folder is shut."""
    answer = await _move(request, into=False)
    await locked_access.extend()
    return answer


async def _move(request: LockedMoveRequest, *, into: bool) -> LockedMoveAnswer:
    try:
        return await locked.move(
            current_project_id(), request.selection, into=into, dry_run=request.dry_run
        )
    except (ValueError, FilterNotMovedError, CursorError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
