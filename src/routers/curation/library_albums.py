"""Curation router sub-module: the library's albums (``{L}`` is ``/library`` of a project).

Thin adapters over :mod:`src.services.library.albums` and :mod:`src.services.library.album_members`.
The Favorites album is served in the list and by id and answers every change with ``409 read_only``.
Every route needs a library project (``409 project_not_library``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.db.queries.item_filter import FilterNotMovedError
from src.routers.curation._api_error import api_error, revision_conflict_error
from src.routers.curation._common import router
from src.schemas.curation.library_browse import (
    Album,
    AlbumCreate,
    AlbumPatch,
    AlbumReorderRequest,
    Albums,
)
from src.schemas.curation.library_organise import (
    LibraryOpResponse,
    PageQuery,
    TimelinePhotos,
    TitledPageQuery,
    TrashRequest,
)
from src.services.curation.list_cursor import CursorError
from src.services.library import album_members, albums
from src.services.library.scope import require_library
from src.services.record.human import RevisionConflictError


TAG = 'Library albums'
LIBRARY = [Depends(require_library)]


def _bad_request(exc: Exception) -> HTTPException:
    if isinstance(exc, CursorError):
        return api_error(400, 'cursor_invalid', str(exc))
    return HTTPException(status_code=400, detail=str(exc))


def _conflict(album_id: str, exc: RevisionConflictError) -> HTTPException:
    return revision_conflict_error(album_id, exc.actual)


@router.get('/library/albums', response_model=Albums, tags=[TAG], dependencies=LIBRARY)
async def list_albums(session: DbSessionDep, page: Annotated[TitledPageQuery, Query()]) -> Albums:
    """The albums: the Favorites album first (on the first page, besides `limit` albums), then the
    albums with the most photos. `q` keeps the albums whose title has a word beginning with each typed
    word (Favorites is one of them when its title does); the total counts the albums kept."""
    try:
        return await albums.list_albums(
            session, current_project_id(), page.cursor, page.limit, page.q
        )
    except CursorError as exc:
        raise _bad_request(exc) from exc


@router.post(
    '/library/albums', response_model=Album, status_code=201, tags=[TAG], dependencies=LIBRARY
)
async def create_album(body: AlbumCreate) -> Album:
    """Make an album, as one operation `album_edit`."""
    return await albums.create_album(current_project_id(), body)


@router.get('/library/albums/{album_id}', response_model=Album, tags=[TAG], dependencies=LIBRARY)
async def get_album(session: DbSessionDep, album_id: str) -> Album:
    """One album (404 for an unknown or deleted one)."""
    return await albums.get_album(session, current_project_id(), album_id)


@router.patch('/library/albums/{album_id}', response_model=Album, tags=[TAG], dependencies=LIBRARY)
async def patch_album(album_id: str, body: AlbumPatch) -> Album:
    """Rename, describe, set the cover (one of its photos) or the sort. 409 `revision_conflict` when
    `expected_revision` is behind; 409 `read_only` for the Favorites album."""
    try:
        return await albums.patch_album(current_project_id(), album_id, body)
    except RevisionConflictError as exc:
        raise _conflict(album_id, exc) from exc


@router.delete('/library/albums/{album_id}', response_model=Album, tags=[TAG], dependencies=LIBRARY)
async def delete_album(album_id: str) -> Album:
    """Hide the album and take its photos out of it (the photos stay in the library); one operation
    `album_edit` that undo brings back. Answers the album as it was."""
    return await album_members.delete_album(current_project_id(), album_id)


@router.get(
    '/library/albums/{album_id}/photos',
    response_model=TimelinePhotos,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def list_album_photos(
    session: DbSessionDep, album_id: str, page: Annotated[PageQuery, Query()]
) -> TimelinePhotos:
    """The album's photos in the album's sort, a page at a time (`bucket` is empty: an album is one
    list)."""
    try:
        return await albums.list_album_photos(
            session, current_project_id(), album_id, cursor=page.cursor, limit=page.limit
        )
    except (CursorError, ValueError, FilterNotMovedError) as exc:
        raise _bad_request(exc) from exc


async def _members(
    album_id: str, mode: album_members.Mode, body: TrashRequest
) -> LibraryOpResponse:
    try:
        return await album_members.change_members(current_project_id(), album_id, mode, body)
    except (CursorError, ValueError, FilterNotMovedError) as exc:
        raise _bad_request(exc) from exc


@router.post(
    '/library/albums/{album_id}/photos',
    response_model=LibraryOpResponse,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def add_album_photos(
    album_id: str, body: TrashRequest, _job_key: JobStartKey = None
) -> LibraryOpResponse:
    """Add a selection to the end of the album, as one operation `album_add`; a photo already in it is
    left alone. More than 200 photos run as a job (`job_id`)."""
    return await _members(album_id, 'add', body)


@router.post(
    '/library/albums/{album_id}/photos/remove',
    response_model=LibraryOpResponse,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def remove_album_photos(
    album_id: str, body: TrashRequest, _job_key: JobStartKey = None
) -> LibraryOpResponse:
    """Take a selection out of the album, as one operation `album_remove`. More than 200 photos run
    as a job (`job_id`)."""
    return await _members(album_id, 'remove', body)


@router.post(
    '/library/albums/{album_id}/photos/reorder',
    response_model=Album,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def reorder_album_photos(album_id: str, body: AlbumReorderRequest) -> Album:
    """Move photos of the album to just after `after_image_id` (null: to the front). Only the moved
    photos are written. 422 for a photo that is not in the album or when the space between two
    positions is used up; 409 `revision_conflict` when `expected_revision` is behind."""
    try:
        return await albums.reorder(
            current_project_id(),
            album_id,
            body.image_ids,
            body.after_image_id,
            body.expected_revision,
        )
    except RevisionConflictError as exc:
        raise _conflict(album_id, exc) from exc
