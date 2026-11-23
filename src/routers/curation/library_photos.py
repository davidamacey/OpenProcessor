"""Curation router sub-module: the library's home counts and one photo's detail, preview and files.

- ``GET {L}``                           the library summary (counts equal to the lists they open)
- ``GET {L}/photos/{image_id}``         one photo with its provenance

``{L}`` is ``/library`` under the bound project; every route refuses a workspace project
(``require_library``).
"""

from __future__ import annotations

from fastapi import Depends, HTTPException

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.db.queries.item_filter.scope import FilterScope
from src.db.session import project_tx
from src.routers.curation._common import router
from src.schemas.curation.library_organise import LibrarySummary, PhotoDetail
from src.services.curation.image_serving import find_photo
from src.services.library.photo_detail import read_photo_detail
from src.services.library.query import library_scope
from src.services.library.scope import require_library
from src.services.library.summary import library_summary


_LIBRARY = [Depends(require_library)]


@router.get('/library', response_model=LibrarySummary, dependencies=_LIBRARY, tags=['Library'])
async def get_library_summary(session: DbSessionDep) -> LibrarySummary:
    """Photo, video, track, favourite, album and place counts of the library, and how far the face
    and people signals have got (pending and failed photos; a skipped one counts as done)."""
    project = current_project_id()
    async with project_tx(session, project):
        return await library_summary(session, FilterScope(project_id=project))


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
