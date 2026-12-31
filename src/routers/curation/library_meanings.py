"""Curation router sub-module: the library's things (``{L}`` is ``/library`` of a project).

``GET {L}/meanings/status`` says whether things are on and why not, ``GET {L}/meanings`` lists them with
their counts, ``GET {L}/meanings/{meaning_id}`` is one of them (its label titles its page),
``GET {L}/meanings/{meaning_id}/photos`` lists its photos, ``GET {L}/photos/{photo_id}/meanings``
lists what one photo was recognized as, ``POST {L}/meanings/build`` queues the job that finds them and
``DELETE {L}/meanings/{meaning_id}/photos/{photo_id}`` takes a wrong match away as one operation the
library's undo takes back. Thin adapters over
:mod:`src.services.library.meanings`; every route needs a library project (409
``project_not_library``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.db.queries.item_filter import FilterNotMovedError
from src.routers.curation._common import router
from src.routers.curation._cursor_params import cursor_refused
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_meanings import (
    MeaningItem,
    MeaningPage,
    MeaningPhotosQuery,
    MeaningsBuildRequest,
    MeaningsQuery,
    MeaningStatus,
    PhotoMeanings,
    PhotoMeaningsQuery,
)
from src.schemas.curation.library_organise import LibraryOpResponse, TimelinePhotos
from src.services.curation.list_cursor import CursorError
from src.services.library.meanings import browse, build, remove, status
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
    the library shows (capped at 10,000: `count_capped`). Without `kind`: themes, settings and utilities
    (screenshots, receipts, documents, whiteboards, slides)."""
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
    '/library/meanings/{meaning_id}/photos',
    response_model=TimelinePhotos,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def list_meaning_photos(
    session: DbSessionDep, meaning_id: str, q: Annotated[MeaningPhotosQuery, Query()]
) -> TimelinePhotos:
    """The photos recognized as the thing, newest first, inside the library's view (a hidden photo
    never shows). `bucket` is empty: it is one list."""
    try:
        return await browse.list_meaning_photos(
            session, current_project_id(), meaning_id, cursor=q.cursor, limit=q.limit
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    except (ValueError, FilterNotMovedError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get(
    '/library/photos/{photo_id}/meanings',
    response_model=PhotoMeanings,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_photo_meanings(
    session: DbSessionDep, photo_id: str, q: Annotated[PhotoMeaningsQuery, Query()]
) -> PhotoMeanings:
    """What one photo was recognized as, best score first; every kind unless `kind` is given."""
    return await browse.meanings_of_photo(session, current_project_id(), photo_id, q.kind)


@router.post('/library/meanings/build', response_model=JobRefWire, tags=[TAG], dependencies=LIBRARY)
async def build_meanings(session: DbSessionDep, body: MeaningsBuildRequest) -> JobRefWire:
    """Queue the build that finds the things in the photos: all photos the last build has not seen
    under the current set, or the given `photo_ids` (up to 1,000) again. A library with no set gets the
    shipped one. 409 `meanings_off` while the library's image model has nothing to score with,
    409 `job_busy` while a build runs."""
    job_id = await build.start_build(session, current_project_id(), body.photo_ids)
    return JobRefWire(
        kind=build.JOB_KIND, kind_label=build.JOB_LABEL, id=job_id, label=build.JOB_LABEL
    )


@router.delete(
    '/library/meanings/{meaning_id}/photos/{photo_id}',
    response_model=LibraryOpResponse,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def remove_meaning_photo(
    meaning_id: str, photo_id: str, _job_key: JobStartKey = None
) -> LibraryOpResponse:
    """ "Not this": take a wrong match away, as one operation `keyword_tag` that undo brings back. The
    removal stays after every re-run. 404 when the photo is not a match of the thing."""
    return await remove.remove_match(current_project_id(), meaning_id, photo_id)
