"""Curation router sub-module: the library's things (``{L}`` is ``/library`` of a project).

``GET {L}/meanings/status`` says whether things are on and why not, ``GET {L}/meanings`` lists them with
their counts, ``GET {L}/meanings/{meaning_id}`` is one of them (its label titles its page) and
``GET {L}/photos/{photo_id}/meanings`` lists what one photo was recognised as. Thin adapters over
:mod:`src.services.library.meanings`; every route needs a library project (409
``project_not_library``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.routers.curation._cursor_params import cursor_refused
from src.schemas.curation.library_create import (
    MeaningItem,
    MeaningPage,
    MeaningsQuery,
    MeaningStatus,
    PhotoMeanings,
    PhotoMeaningsQuery,
)
from src.services.curation.list_cursor import CursorError
from src.services.library.meanings import browse, status
from src.services.library.scope import require_library


TAG = 'Library things'
LIBRARY = [Depends(require_library)]


@router.get(
    '/library/meanings/status', response_model=MeaningStatus, tags=[TAG], dependencies=LIBRARY
)
async def get_meanings_status(session: DbSessionDep) -> MeaningStatus:
    """Whether things are on for this library, with a served sentence that says why not. It is worked
    out from the document and the library's image model; nothing is stored for it."""
    return await status.meanings_status(session, current_project_id())


@router.get('/library/meanings', response_model=MeaningPage, tags=[TAG], dependencies=LIBRARY)
async def list_meanings(session: DbSessionDep, q: Annotated[MeaningsQuery, Query()]) -> MeaningPage:
    """The things that hold photos, most photos first, with their headings. A count is the photos
    the library shows (capped at 10,000: `count_capped`). Without `kind`: themes and settings."""
    try:
        return await browse.list_meanings(
            session, current_project_id(), kinds=q.kind, cursor=q.cursor, limit=q.limit
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@router.get(
    '/library/meanings/{meaning_id}', response_model=MeaningItem, tags=[TAG], dependencies=LIBRARY
)
async def get_meaning(session: DbSessionDep, meaning_id: str) -> MeaningItem:
    """One thing as the list serves it: its label and its count. 404 for an unknown one."""
    return await browse.read_meaning(session, current_project_id(), meaning_id)


@router.get(
    '/library/photos/{photo_id}/meanings',
    response_model=PhotoMeanings,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_photo_meanings(
    session: DbSessionDep, photo_id: str, q: Annotated[PhotoMeaningsQuery, Query()]
) -> PhotoMeanings:
    """What one photo was recognised as, best score first; every kind unless `kind` is given."""
    return await browse.meanings_of_photo(session, current_project_id(), photo_id, q.kind)
