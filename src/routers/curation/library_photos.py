"""Curation router sub-module: the library's home counts and one photo's detail, preview and files.

- ``GET {L}``                           the library summary (counts equal to the lists they open)
- ``GET {L}/photos/by_content/{image_id}``  whether this library holds the photo with that content id
- ``GET {L}/photos/{image_id}``         one photo with its provenance
- ``GET {L}/photos/{image_id}/focus``   the photo's focus grid with the regions and the cause read from it
- ``GET {L}/photos/{image_id}/text``    the photo's lines of text with their boxes
- ``GET {L}/photos/{image_id}/preview`` the 1600 px picture, rendered on its first view
- ``GET {L}/photos/{image_id}/files/{role}``  one member file of the photo's bundle

``{L}`` is ``/library`` under the bound project; every route refuses a workspace project
(``require_library``).
"""

from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import Depends, HTTPException, Query, Response
from fastapi.responses import FileResponse

from src.config.project_context import current_project_id
from src.core.cache_headers import KEYED_PRIVATE
from src.core.db_session import DbSessionDep
from src.core.store_response import content_disposition, store_response
from src.core.untrusted_file import UNTRUSTED_FILE_HEADERS
from src.db.session import async_session_factory, project_tx
from src.domain.picture_levels import PREVIEW_SIDE
from src.domain.stored_file import StoredFile
from src.routers.curation._common import router
from src.routers.curation._common_models import CacheKeyQ
from src.routers.curation._derived_send import protected, send_derived, source_missing
from src.schemas.curation.library_focus import FocusMap
from src.schemas.curation.library_organise import (
    ByContentResponse,
    FileRole,
    LibrarySummary,
    PhotoTextLines,
)
from src.schemas.curation.library_photo_detail import PhotoDetail
from src.services.curation.derived_files import rendition_store_key
from src.services.curation.image_serving import derived_photo, find_photo
from src.services.library import query
from src.services.library.focus import read_focus
from src.services.library.member_files import find_member_file, member_present
from src.services.library.photo_detail import library_holds, read_photo_detail
from src.services.library.photo_text import photo_text_lines
from src.services.library.query import library_scope
from src.services.library.scope import require_library
from src.services.library.summary import library_summary


_LIBRARY = [Depends(require_library)]
# A derived file is written only when its key is missing (derived_files.rendition_store_key) and the
# key names the photo's image id (derived_keys), which is derived from the content at first ingest and stays the
# photo's id when a folder file is edited in place; the refresh of such a photo deletes its derived files, so they
# are rendered again from the new bytes.
_PREVIEW_HEADERS = {'Cache-Control': KEYED_PRIVATE}


@router.get('/library', response_model=LibrarySummary, dependencies=_LIBRARY, tags=['Library'])
async def get_library_summary(session: DbSessionDep) -> LibrarySummary:
    """Photo, video, track, favorite, album and place counts of the library, and how far the face
    and people signals have got (pending and failed photos; a skipped one counts as done)."""
    project = current_project_id()
    async with project_tx(session, project):
        scope = await query.library_scope(session, project, positions=False)
        return await library_summary(session, scope)


@router.get(
    '/library/photos/by_content/{image_id}',
    response_model=ByContentResponse,
    dependencies=_LIBRARY,
    tags=['Library'],
)
async def get_photo_by_content(image_id: str, session: DbSessionDep) -> ByContentResponse:
    """Whether this library holds the photo with that image id. The id derives from the bytes, so a
    workspace project's image has the same id here when this library has the same file."""
    project = current_project_id()
    async with project_tx(session, project):
        present = await library_holds(session, project, image_id)
    return ByContentResponse(image_id=image_id, present=present)


@router.get(
    '/library/photos/{image_id}',
    response_model=PhotoDetail,
    dependencies=_LIBRARY,
    tags=['Library'],
)
async def get_photo_detail(image_id: str, session: DbSessionDep) -> PhotoDetail:
    """One photo with everything the info panel shows: its file, the effective capture (each time and
    offset names its source), place, objects, text, keywords, albums, signals, people and faces, and
    the other files of its bundle. A position is served only as the location policy allows. 404 for
    an id this library does not hold."""
    project = current_project_id()
    found = await find_photo(session, project, image_id)
    async with project_tx(session, project):
        scope = await library_scope(session, project)
        detail = await read_photo_detail(
            session, project, scope.location_policy or 'store', found.photo_key
        )
    if detail is None:
        raise HTTPException(status_code=404, detail=f'image not found: {image_id}')
    return detail


@router.get(
    '/library/photos/{image_id}/focus',
    response_model=FocusMap,
    dependencies=_LIBRARY,
    tags=['Library'],
)
async def get_photo_focus(image_id: str, session: DbSessionDep) -> FocusMap:
    """How sharp each cell of the photo is, with the boxes and the cause the blur rule read from the grid. 404
    `grid_absent` for a photo with no stored grid (nothing is computed here), 404 for an id this library does not
    hold. No face region while faces are off or covered in the app."""
    project = current_project_id()
    found = await find_photo(session, project, image_id)
    async with project_tx(session, project):
        return await read_focus(session, project, found.photo_key)


@router.get(
    '/library/photos/{image_id}/text',
    response_model=PhotoTextLines,
    dependencies=_LIBRARY,
    tags=['Library'],
)
async def get_photo_text_lines(image_id: str, session: DbSessionDep) -> PhotoTextLines:
    """The lines of text read in the photo, in reading order, each with its box in the displayed
    photo, so a person can pick one and copy it. Empty when no text was read. 404 for an id this
    library does not hold."""
    project = current_project_id()
    found = await find_photo(session, project, image_id)
    async with project_tx(session, project):
        return await photo_text_lines(session, project, image_id, found.photo_key)


@router.get(
    '/library/photos/{image_id}/preview',
    response_class=Response,
    dependencies=_LIBRARY,
    tags=['Library'],
)
async def get_photo_preview(
    image_id: str,
    c: CacheKeyQ = None,
) -> Response:
    """The photo as a JPEG at most 1600 px long, written once on its first view and kept. No
    database session is open while the image engine works; a busy engine answers 503 with
    `Retry-After`, a photo whose original is gone the typed `source_missing` 404."""
    del c  # a cache key for the client: the picture is named by the photo
    async with async_session_factory()() as session:
        found = await find_photo(session, current_project_id(), image_id)
    photo = derived_photo(found)
    return await send_derived(
        rendition_store_key(photo, PREVIEW_SIDE),
        photo.image_path,
        _PREVIEW_HEADERS,
        'preview render failed',
        locked=photo.locked,
    )


@router.get(
    '/library/photos/{image_id}/files/{role}',
    response_class=Response,
    dependencies=_LIBRARY,
    tags=['Library'],
)
async def get_member_file(
    image_id: str,
    role: FileRole,
    n: Annotated[
        int, Query(ge=0, le=999, description='Which file of the role, in storage-key order.')
    ] = 0,
    c: CacheKeyQ = None,
) -> Response:
    """One other file of the photo's bundle (motion clip, edited copy, recipe, raw file or sidecar),
    as stored. 404 when the photo has no such file, `source_missing` when the file is gone."""
    del c  # a cache key for the client: the picture is named by the photo
    project = current_project_id()
    async with async_session_factory()() as session:
        found = await find_photo(session, project, image_id)
        async with project_tx(session, project):
            member = await find_member_file(session, project, found.photo_key, role, n)
    if not await asyncio.to_thread(member_present, member):
        raise source_missing(member.key if member.path is None else str(member.path))
    if member.path is None:
        return store_response(
            StoredFile(
                member.key,
                member.media_type,
                {
                    'Content-Disposition': content_disposition(member.display_name, 'inline'),
                    **protected(UNTRUSTED_FILE_HEADERS, locked=found.locked),
                },
            )
        )
    return FileResponse(
        member.path,
        media_type=member.media_type,
        filename=member.display_name,
        content_disposition_type='inline',
        headers=protected(UNTRUSTED_FILE_HEADERS, locked=found.locked),
    )
