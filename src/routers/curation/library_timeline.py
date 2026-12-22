"""Curation router sub-module: the library timeline.

``GET {L}/timeline/buckets`` gives the month (year, day) counts first, newest first and the photos
with no date last; ``GET {L}/timeline/photos`` serves one bucket (a month, a year, a day or ``undated``) page by page;
``GET {L}/timeline/locate`` says in which bucket a date or a photo sits and at which index;
``GET {L}/photos/{image_id}/neighbours`` gives the photos before and after one (up to ``reach`` each
way, one answer) in the list it was opened from; ``GET {L}/rules/schema`` gives the fields a saved rule may test, ``GET {L}/rules/presets`` the ready-made rules, ``POST {L}/search/save`` keeps a search, and the
``{L}/smart_albums`` routes store, list, evaluate and preview saved rules; ``GET {L}/facets`` counts
the photos each value of a field would leave. Every route needs a
library project (409 ``project_not_library``) and the list routes take the library
filter as query parameters (a FastAPI query-parameter model,
https://fastapi.tiangolo.com/tutorial/query-param-models/).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any

from fastapi import Depends, HTTPException, Query, Request, Response

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.domain.library_rules import RuleError
from src.routers._read_only import READ_ONLY_POST
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.routers.curation._search_params import ready_text_tower, search_executor
from src.schemas.curation.library_browse import Facets, FacetsQuery
from src.schemas.curation.library_moment import MomentPhotos
from src.schemas.curation.library_organise import (
    NeighboursQuery,
    PageQuery,
    PhotoNeighbours,
    TimelineBuckets,
    TimelineBucketsQuery,
    TimelineLocate,
    TimelineLocateQuery,
    TimelinePhotosQuery,
)
from src.schemas.curation.library_rules import (
    RuleInvalidDetail,
    RulePresets,
    RulePreview,
    RulePreviewRequest,
    RuleSchema,
    SearchSaveRequest,
    SmartAlbum,
    SmartAlbums,
    SmartAlbumWrite,
)
from src.services.library import facets, neighbours, search, smart_albums, timeline
from src.services.library.scope import require_library


if TYPE_CHECKING:
    from enum import Enum


_LIBRARY = [Depends(require_library)]


def _bad_request(exc: ValueError) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


def _not_found(exc: timeline.PhotoNotInLibraryError) -> HTTPException:
    return api_error(404, 'not_found', f'photo {exc.args[0]!r} is not in this list of the library')


def _no_smart_album(exc: smart_albums.SmartAlbumNotFoundError) -> HTTPException:
    return api_error(404, 'not_found', f'smart album {exc.args[0]!r} is not in this library')


def _rule_invalid(exc: RuleError) -> HTTPException:
    detail = RuleInvalidDetail(error='rule_invalid', message=exc.message, path=exc.path)
    return HTTPException(status_code=422, detail=detail.model_dump())


_SMART_TAGS: list[str | Enum] = ['Library smart albums']
_RULE_INVALID: dict[int | str, dict[str, Any]] = {
    422: {'description': '`rule_invalid`: `detail` is a `RuleInvalidDetail`.'}
}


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
    response_model=MomentPhotos,
    tags=['Library timeline'],
    dependencies=_LIBRARY,
)
async def get_timeline_photos(
    session: DbSessionDep, q: Annotated[TimelinePhotosQuery, Query()]
) -> MomentPhotos:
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
    request: Request,
    session: DbSessionDep,
    image_id: str,
    q: Annotated[NeighboursQuery, Query()],
) -> PhotoNeighbours:
    """Up to `reach` photos before and after this one in `context` (in `order`), nearest first, in
    one answer, with its position and the context's total. A `search` context ranks `q` or `example_image_id` as `GET {L}/search` does."""
    try:
        return await neighbours.neighbours(
            session,
            current_project_id(),
            image_id,
            q,
            search.TextEncoder(
                lambda space: ready_text_tower(request, 'the library search', space),
                search_executor(),
            ),
        )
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


@router.get(
    '/library/rules/presets',
    response_model=RulePresets,
    tags=['Library smart albums'],
    dependencies=_LIBRARY,
)
async def get_rule_presets() -> RulePresets:
    """The ready-made rules the library can run; saving one is `POST {L}/smart_albums`."""
    return smart_albums.rule_presets()


@router.post(
    '/library/search/save',
    response_model=SmartAlbum,
    status_code=201,
    responses=_RULE_INVALID,
    tags=_SMART_TAGS,
    dependencies=_LIBRARY,
)
async def post_search_save(session: DbSessionDep, body: SearchSaveRequest) -> SmartAlbum:
    """Keep a search as a saved search: its filter and its words or example photo, run again on the
    library's encoder when opened (`GET {L}/search?smart_album=<id>`). With neither words nor an
    example it is a plain smart album."""
    try:
        return await smart_albums.save_search(session, current_project_id(), body)
    except RuleError as exc:
        raise _rule_invalid(exc) from exc
    except ValueError as exc:
        raise _bad_request(exc) from exc


@router.get(
    '/library/smart_albums', response_model=SmartAlbums, tags=_SMART_TAGS, dependencies=_LIBRARY
)
async def get_smart_albums(session: DbSessionDep, q: Annotated[PageQuery, Query()]) -> SmartAlbums:
    """The smart albums and saved searches, oldest first, each with its count and cover."""
    try:
        return await smart_albums.list_smart_albums(session, current_project_id(), q)
    except ValueError as exc:
        raise _bad_request(exc) from exc


@router.post(
    '/library/smart_albums',
    response_model=SmartAlbum,
    status_code=201,
    responses=_RULE_INVALID,
    tags=_SMART_TAGS,
    dependencies=_LIBRARY,
)
async def post_smart_album(session: DbSessionDep, body: SmartAlbumWrite) -> SmartAlbum:
    """Save a rule as a smart album or a saved search."""
    try:
        return await smart_albums.create_smart_album(session, current_project_id(), body)
    except RuleError as exc:
        raise _rule_invalid(exc) from exc
    except ValueError as exc:
        raise _bad_request(exc) from exc


@router.post(
    '/library/smart_albums/preview',
    response_model=RulePreview,
    responses=_RULE_INVALID,
    openapi_extra=READ_ONLY_POST,
    tags=_SMART_TAGS,
    dependencies=_LIBRARY,
)
async def post_smart_album_preview(
    request: Request, session: DbSessionDep, body: RulePreviewRequest
) -> RulePreview:
    """The count and first photos of an unsaved rule; writes nothing. A saved search's meaning is
    ranked by the search route's own list."""
    try:
        return await smart_albums.preview_rule(
            session,
            current_project_id(),
            body,
            search.TextEncoder(
                lambda space: ready_text_tower(request, 'the library search', space),
                search_executor(),
            ),
        )
    except RuleError as exc:
        raise _rule_invalid(exc) from exc
    except ValueError as exc:
        raise _bad_request(exc) from exc


@router.get(
    '/library/smart_albums/{smart_album_id}',
    response_model=SmartAlbum,
    tags=_SMART_TAGS,
    dependencies=_LIBRARY,
)
async def get_smart_album(session: DbSessionDep, smart_album_id: str) -> SmartAlbum:
    """One smart album with its count and cover."""
    try:
        return await smart_albums.get_smart_album(session, current_project_id(), smart_album_id)
    except smart_albums.SmartAlbumNotFoundError as exc:
        raise _no_smart_album(exc) from exc
    except ValueError as exc:
        raise _bad_request(exc) from exc


@router.get(
    '/library/smart_albums/{smart_album_id}/photos',
    response_model=MomentPhotos,
    tags=_SMART_TAGS,
    dependencies=_LIBRARY,
)
async def get_smart_album_photos(
    session: DbSessionDep, smart_album_id: str, q: Annotated[TimelinePhotosQuery, Query()]
) -> MomentPhotos:
    """One page of a bucket of the photos the smart album keeps."""
    try:
        return await smart_albums.smart_album_photos(
            session, current_project_id(), smart_album_id, q
        )
    except ValueError as exc:
        raise _bad_request(exc) from exc


@router.put(
    '/library/smart_albums/{smart_album_id}',
    response_model=SmartAlbum,
    responses=_RULE_INVALID,
    tags=_SMART_TAGS,
    dependencies=_LIBRARY,
)
async def put_smart_album(
    session: DbSessionDep, smart_album_id: str, body: SmartAlbumWrite
) -> SmartAlbum:
    """Replace a smart album's title, kind, rule and pin."""
    try:
        return await smart_albums.save_smart_album(
            session, current_project_id(), smart_album_id, body
        )
    except smart_albums.SmartAlbumNotFoundError as exc:
        raise _no_smart_album(exc) from exc
    except RuleError as exc:
        raise _rule_invalid(exc) from exc
    except ValueError as exc:
        raise _bad_request(exc) from exc


@router.delete(
    '/library/smart_albums/{smart_album_id}',
    status_code=204,
    tags=_SMART_TAGS,
    dependencies=_LIBRARY,
)
async def delete_smart_album(session: DbSessionDep, smart_album_id: str) -> Response:
    """Delete a smart album; there is no undo."""
    try:
        await smart_albums.delete_smart_album(session, current_project_id(), smart_album_id)
    except smart_albums.SmartAlbumNotFoundError as exc:
        raise _no_smart_album(exc) from exc
    return Response(status_code=204)


@router.get(
    '/library/facets', response_model=Facets, tags=['Library timeline'], dependencies=_LIBRARY
)
async def get_facets(session: DbSessionDep, q: Annotated[FacetsQuery, Query()]) -> Facets:
    """For each asked field (repeat `fields`), its values with the photos each would leave, most
    photos first, at most `limit` per field."""
    try:
        return await facets.facets(session, current_project_id(), q)
    except ValueError as exc:
        raise _bad_request(exc) from exc
