"""Curation router sub-module: the library timeline.

``GET {L}/timeline/buckets`` gives the month (year, day) counts first, newest first and the photos
with no date last; ``GET {L}/timeline/photos`` serves one bucket (a month, a year, a day or ``undated``) page by page;
``GET {L}/timeline/locate`` says in which bucket a date or a photo sits and at which index;
``GET {L}/photos/{image_id}/neighbours`` gives the photo before and after one in the list it was
opened from; ``GET {L}/rules/schema`` gives the fields a saved rule may test. Every route needs a
library project (409 ``project_not_library``) and the list routes take the library
filter as query parameters (a FastAPI query-parameter model,
https://fastapi.tiangolo.com/tutorial/query-param-models/).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.schemas.curation.library_organise import (
    NeighboursQuery,
    PhotoNeighbours,
    TimelineBuckets,
    TimelineBucketsQuery,
    TimelineLocate,
    TimelineLocateQuery,
    TimelinePhotos,
    TimelinePhotosQuery,
)
from src.schemas.curation.library_rules import RuleSchema
from src.services.library import smart_albums, timeline
from src.services.library.scope import require_library


_LIBRARY = [Depends(require_library)]


def _bad_request(exc: ValueError) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


def _not_found(exc: timeline.PhotoNotInLibraryError) -> HTTPException:
    return api_error(404, 'not_found', f'photo {exc.args[0]!r} is not in this list of the library')


@router.get(
    '/library/timeline/buckets',
    response_model=TimelineBuckets,
    tags=['Library timeline'],
    dependencies=_LIBRARY,
)
async def get_timeline_buckets(
    session: DbSessionDep, q: Annotated[TimelineBucketsQuery, Query()]
) -> TimelineBuckets:
    """The buckets with their counts and first and last times; `undated` last when non-empty."""
    try:
        return await timeline.timeline_buckets(session, current_project_id(), q)
    except ValueError as exc:
        raise _bad_request(exc) from exc


@router.get(
    '/library/timeline/photos',
    response_model=TimelinePhotos,
    tags=['Library timeline'],
    dependencies=_LIBRARY,
)
async def get_timeline_photos(
    session: DbSessionDep, q: Annotated[TimelinePhotosQuery, Query()]
) -> TimelinePhotos:
    """One page of a bucket (`undated` for the photos with no date), newest first or by `added`."""
    try:
        return await timeline.timeline_photos(session, current_project_id(), q)
    except ValueError as exc:
        raise _bad_request(exc) from exc


@router.get(
    '/library/timeline/locate',
    response_model=TimelineLocate,
    tags=['Library timeline'],
    dependencies=_LIBRARY,
)
async def get_timeline_locate(
    session: DbSessionDep, q: Annotated[TimelineLocateQuery, Query()]
) -> TimelineLocate:
    """The bucket of a date or a photo and its index inside the bucket (404 for a photo the list
    leaves out)."""
    try:
        return await timeline.locate(session, current_project_id(), q)
    except timeline.PhotoNotInLibraryError as exc:
        raise _not_found(exc) from exc
    except ValueError as exc:
        raise _bad_request(exc) from exc


@router.get(
    '/library/photos/{image_id}/neighbours',
    response_model=PhotoNeighbours,
    tags=['Library timeline'],
    dependencies=_LIBRARY,
)
async def get_photo_neighbours(
    session: DbSessionDep, image_id: str, q: Annotated[NeighboursQuery, Query()]
) -> PhotoNeighbours:
    """The photo before and after this one in `context`, its position and the context's total."""
    try:
        return await timeline.neighbours(session, current_project_id(), image_id, q)
    except timeline.PhotoNotInLibraryError as exc:
        raise _not_found(exc) from exc
    except ValueError as exc:
        raise _bad_request(exc) from exc


@router.get(
    '/library/rules/schema',
    response_model=RuleSchema,
    tags=['Library smart albums'],
    dependencies=_LIBRARY,
)
async def get_rule_schema() -> RuleSchema:
    """The fields a rule may test, their operators and value editors, and the limits."""
    return smart_albums.rule_schema()
