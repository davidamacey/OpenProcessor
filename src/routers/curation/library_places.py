"""Curation router sub-module: the places of the library and its map.

``GET {L}/places`` lists the countries, regions and towns the photos were taken in with counts and
covers (the place data is GeoNames, matched offline by the place job).
``GET {L}/map/routes`` serves the GPS tracks in view as GeoJSON lines and the videos that have one as
markers. ``GET {L}/map`` says whether the library has a map and gives its tile settings; ``GET {L}/map/cells``
serves the photos the library filter keeps as a GeoJSON FeatureCollection of grid cells at a zoom
(``application/geo+json``, RFC 7946) from the position after the edits and geotags. Both follow the
project's ``location_policy``. Every route needs a library project (409 ``project_not_library``).
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import Depends, HTTPException, Query
from fastapi.responses import JSONResponse

from src.config import get_curation_config
from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.domain.geo_box import parse_geo_box
from src.routers.curation._common import router
from src.schemas.curation.library_browse import Places, PlacesQuery
from src.schemas.curation.map import (
    LibraryMapCellsQuery,
    LibraryMapRoutesQuery,
    MapCellCollection,
    MapMeta,
    MapRouteCollection,
)
from src.services.curation.list_cursor import CursorError
from src.services.library import map as library_map, place_list, timeline
from src.services.library.scope import require_library


GEOJSON = 'application/geo+json'
_LIBRARY = [Depends(require_library)]


def _bad_request(exc: ValueError) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


@router.get('/library/map', response_model=MapMeta, tags=['Library map'], dependencies=_LIBRARY)
async def get_library_map(session: DbSessionDep) -> MapMeta:
    """Whether the library has a map (a position and a policy that allows it), the box around its
    positions and the tile template the browser draws with."""
    config = get_curation_config()
    return await library_map.library_map_meta(
        session,
        current_project_id(),
        tile_url=config.map_tile_url,
        tile_attribution=config.map_tile_attribution,
    )


@router.get(
    '/library/map/cells',
    response_model=None,
    responses={200: {'model': MapCellCollection, 'content': {GEOJSON: {}}}},
    tags=['Library map'],
    dependencies=_LIBRARY,
)
async def get_library_map_cells(
    session: DbSessionDep, q: Annotated[LibraryMapCellsQuery, Query()]
) -> Any:
    """Grid cells of the photos the filter keeps that have a position, as GeoJSON Points at each
    cell's centroid. Capped at 5000 cells (`truncated`: zoom in)."""
    try:
        box = (
            None
            if q.bbox is None
            else parse_geo_box(q.bbox, 'bbox needs west,south,east,north in degrees')
        )
        collection = await library_map.library_map_cells(
            session, current_project_id(), timeline.filter_of(q), zoom=q.zoom, box=box
        )
    except ValueError as exc:
        raise _bad_request(exc) from exc
    return JSONResponse(collection.model_dump(mode='json'), media_type=GEOJSON)


@router.get(
    '/library/map/routes',
    response_model=None,
    responses={200: {'model': MapRouteCollection, 'content': {GEOJSON: {}}}},
    tags=['Library map'],
    dependencies=_LIBRARY,
)
async def get_library_map_routes(
    session: DbSessionDep, q: Annotated[LibraryMapRoutesQuery, Query()]
) -> Any:
    """The GPS tracks in view (a video's own or a GPX file's) as GeoJSON LineStrings, and a Point for
    each video that has a track, whose page plays it beside its route. At most 500 tracks, newest
    first (`truncated`: zoom in or narrow the dates)."""
    try:
        box = (
            None
            if q.bbox is None
            else parse_geo_box(q.bbox, 'bbox needs west,south,east,north in degrees')
        )
        collection = await library_map.library_map_routes(session, current_project_id(), q, box=box)
    except ValueError as exc:
        raise _bad_request(exc) from exc
    return JSONResponse(collection.model_dump(mode='json'), media_type=GEOJSON)


@router.get(
    '/library/places', response_model=Places, tags=['Library places'], dependencies=_LIBRARY
)
async def get_library_places(session: DbSessionDep, q: Annotated[PlacesQuery, Query()]) -> Places:
    """The places at `level` (country, region or town) under the filter, most photos first; `parent`
    is the `key` of the place to drill into. Each `key` is a value of the `place` filter."""
    try:
        return await place_list.places(session, current_project_id(), q)
    except (ValueError, CursorError) as exc:
        raise _bad_request(exc) from exc
