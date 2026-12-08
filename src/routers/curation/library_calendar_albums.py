"""Curation router sub-module: the albums of calendar entries (``{L}`` is ``/library`` of a project).

Thin adapters over :mod:`src.services.library.calendar.albums`. ``GET {L}/calendar/albums`` lists the
suggestions; ``POST {L}/calendar/albums`` makes the saved album of an entry at once (a second call answers the
album that exists); ``.../save`` keeps a suggestion and ``.../dismiss`` drops it for good. ``POST
{L}/smart_albums/{smart_album_id}/photos`` and ``.../photos/remove`` add or take out photos by hand (each is the
other's undo) and ``PATCH .../mode`` sets ``sync`` or ``add_only``; all three answer ``409`` for an album that is
not of a calendar entry. Every route needs a library project (``409 project_not_library``).
"""

from typing import Annotated

from fastapi import Depends, HTTPException, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.schemas.curation.library_organise import PageQuery
from src.schemas.curation.library_rules import SmartAlbum
from src.schemas.curation.library_today import (
    CalendarAlbumCreate,
    CalendarAlbums,
    SmartAlbumCandidates,
    SmartAlbumModePatch,
    SmartAlbumPhotosRequest,
    SmartAlbumTakeOut,
)
from src.services.curation.list_cursor import CursorError
from src.services.library.calendar import albums
from src.services.library.scope import require_library


TAG = 'Library calendar albums'
LIBRARY = [Depends(require_library)]


def _bad_request(exc: ValueError) -> HTTPException:
    if isinstance(exc, CursorError):
        return api_error(400, 'cursor_invalid', str(exc))
    return HTTPException(status_code=400, detail=str(exc))


@router.get(
    '/library/calendar/albums', response_model=CalendarAlbums, tags=[TAG], dependencies=LIBRARY
)
async def list_calendar_albums(
    session: DbSessionDep, page: Annotated[PageQuery, Query()]
) -> CalendarAlbums:
    """The suggested albums of calendar entries, newest first, each with its entry, its photo count now and
    a cover."""
    try:
        return await albums.list_calendar_albums(session, current_project_id(), page)
    except CursorError as exc:
        raise _bad_request(exc) from exc


@router.post(
    '/library/calendar/albums', response_model=SmartAlbum, tags=[TAG], dependencies=LIBRARY
)
async def post_calendar_album(session: DbSessionDep, body: CalendarAlbumCreate) -> SmartAlbum:
    """Make the saved album of a calendar entry at once. A second call for the same entry answers the album
    that exists."""
    return await albums.make_album(session, current_project_id(), body)


@router.post(
    '/library/calendar/albums/{smart_album_id}/save',
    response_model=SmartAlbum,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def post_calendar_album_save(session: DbSessionDep, smart_album_id: str) -> SmartAlbum:
    """Keep a suggested album."""
    return await albums.save(session, current_project_id(), smart_album_id)


@router.post(
    '/library/calendar/albums/{smart_album_id}/dismiss',
    response_model=SmartAlbum,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def post_calendar_album_dismiss(session: DbSessionDep, smart_album_id: str) -> SmartAlbum:
    """Dismiss a suggestion for good: its entry is never suggested again."""
    return await albums.dismiss(session, current_project_id(), smart_album_id)


@router.post(
    '/library/smart_albums/{smart_album_id}/photos',
    response_model=SmartAlbum,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def post_album_photos(
    session: DbSessionDep, smart_album_id: str, body: SmartAlbumPhotosRequest
) -> SmartAlbum:
    """Add photos to the album of a calendar entry by hand; `.../photos/remove` is its undo."""
    try:
        return await albums.add_photos(session, current_project_id(), smart_album_id, body)
    except ValueError as exc:
        raise _bad_request(exc) from exc


@router.get(
    '/library/smart_albums/{smart_album_id}/candidates',
    response_model=SmartAlbumCandidates,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_album_candidates(
    session: DbSessionDep, smart_album_id: str, page: Annotated[PageQuery, Query()]
) -> SmartAlbumCandidates:
    """The photos of the entry's window the album does not hold (a utility photo, or one taken out), paged;
    each carries the served mark that says why it is not in."""
    try:
        return await albums.candidates(session, current_project_id(), smart_album_id, page)
    except CursorError as exc:
        raise _bad_request(exc) from exc


@router.post(
    '/library/smart_albums/{smart_album_id}/photos/remove',
    response_model=SmartAlbumTakeOut,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def post_album_photos_remove(
    session: DbSessionDep, smart_album_id: str, body: SmartAlbumPhotosRequest
) -> SmartAlbumTakeOut:
    """Take photos out of the album of a calendar entry by hand, as one operation: `op_id` undoes it
    (`POST {L}/operations/{op_id}/undo`)."""
    try:
        return await albums.remove_photos(session, current_project_id(), smart_album_id, body)
    except ValueError as exc:
        raise _bad_request(exc) from exc


@router.patch(
    '/library/smart_albums/{smart_album_id}/mode',
    response_model=SmartAlbum,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def patch_album_mode(
    session: DbSessionDep, smart_album_id: str, body: SmartAlbumModePatch
) -> SmartAlbum:
    """Set the album's mode: `sync` follows the rule, `add_only` keeps every photo once in."""
    return await albums.set_mode(session, current_project_id(), smart_album_id, body)
