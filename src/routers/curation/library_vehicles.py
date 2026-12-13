"""Curation router sub-module: the library's vehicles, the photos and videos grouped by the plate text read in them.

- ``GET {L}/vehicles``                            the vehicles: plate order, or with a search by count, time or clearness
- ``GET {L}/vehicles/{vehicle_id}``               one vehicle
- ``GET {L}/vehicles/{vehicle_id}/sightings``     where and when it was read, in photos and videos
- ``GET {L}/vehicles/{vehicle_id}/map``           its positioned sightings as drives
- ``GET {L}/vehicles/{vehicle_id}/together``      the plates read in the same photo or video moment
- ``GET {L}/vehicles/{vehicle_id}/nearby``        the plates read near its places

Thin adapters over :mod:`src.services.library.vehicles` and :mod:`src.services.library.sightings`; ``{L}`` is
``/library`` of a library project. Every route answers 400 ``plate_text_off`` while plate reading is off for the library.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Path, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.schemas.curation.library_vehicles import (
    Vehicle,
    VehicleMap,
    VehicleMapQuery,
    VehicleNearby,
    VehicleNearbyQuery,
    VehiclePage,
    VehicleSightings,
    VehicleSightingsQuery,
    VehiclesQuery,
    VehicleTogether,
    VehicleTogetherQuery,
)
from src.services.curation.list_cursor import CursorError
from src.services.library import sightings, vehicles
from src.services.library.scope import require_library


TAG = 'Library vehicles'
_LIBRARY = [Depends(require_library)]
VehicleIdP = Annotated[
    str,
    Path(
        min_length=1,
        max_length=32,
        pattern=r'^[^\W_]+$',
        description="The vehicle's id: its plate text folded to letters and digits, upper case.",
    ),
]


def _bad_cursor(exc: CursorError) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


@router.get('/library/vehicles', response_model=VehiclePage, dependencies=_LIBRARY, tags=[TAG])
async def get_vehicles(session: DbSessionDep, q: Annotated[VehiclesQuery, Query()]) -> VehiclePage:
    """The vehicles of the library, one per plate text as the search folds it (`ABC-123` is `ABC123`; `AB0123` and
    `ABD123` are two): the sightings in photos and videos, the first and last time seen, the clearness of the best
    reading and the cover with it. `q` finds plate texts exactly, by a fragment, or with up to two wrong characters, and
    a letter that looks like a digit finds both. Without `q` the list is in plate order; with it also by count, time or
    clearness (`sorts` says which). 400 `plate_text_off` while plate reading is off, `text_too_short`,
    `fuzzy_not_supported` or `plate_text_too_many` for a `q` the search cannot take, `vehicle_sort_needs_search` for a
    sort that needs `q`."""
    try:
        return await vehicles.list_vehicles(session, current_project_id(), q)
    except CursorError as exc:
        raise _bad_cursor(exc) from exc


@router.get(
    '/library/vehicles/{vehicle_id}', response_model=Vehicle, dependencies=_LIBRARY, tags=[TAG]
)
async def get_vehicle(vehicle_id: VehicleIdP, session: DbSessionDep) -> Vehicle:
    """One vehicle. 400 `plate_text_off` while plate reading is off; 404 `vehicle_not_found` when no
    visible photo or video holds the plate."""
    return await vehicles.get_vehicle(session, current_project_id(), vehicle_id)


@router.get(
    '/library/vehicles/{vehicle_id}/sightings',
    response_model=VehicleSightings,
    dependencies=_LIBRARY,
    tags=[TAG],
)
async def get_vehicle_sightings(
    vehicle_id: VehicleIdP, session: DbSessionDep, q: Annotated[VehicleSightingsQuery, Query()]
) -> VehicleSightings:
    """The times the plate was read, in photos and videos, newest or oldest first (keyset paged), each with its
    thumbnail, the reading with its box, the time, the place and what to open. 400 `plate_text_off`;
    400 `vehicle_too_many_sightings` for a plate read more than 20,000 times in the range (narrow it with `from` and
    `to`)."""
    try:
        return await sightings.vehicle_sightings(session, current_project_id(), vehicle_id, q)
    except CursorError as exc:
        raise _bad_cursor(exc) from exc


@router.get(
    '/library/vehicles/{vehicle_id}/map',
    response_model=VehicleMap,
    dependencies=_LIBRARY,
    tags=[TAG],
)
async def get_vehicle_map(
    vehicle_id: VehicleIdP, session: DbSessionDep, q: Annotated[VehicleMapQuery, Query()]
) -> VehicleMap:
    """The dated, positioned sightings in time order as drives (a gap over 30 minutes starts a new one), thinned to
    2,000 points. Empty with a served sentence when the library keeps no positions. 400 `plate_text_off`,
    `vehicle_too_many_sightings`."""
    return await sightings.vehicle_map(session, current_project_id(), vehicle_id, q)


@router.get(
    '/library/vehicles/{vehicle_id}/together',
    response_model=VehicleTogether,
    dependencies=_LIBRARY,
    tags=[TAG],
)
async def get_vehicle_together(
    vehicle_id: VehicleIdP, session: DbSessionDep, q: Annotated[VehicleTogetherQuery, Query()]
) -> VehicleTogether:
    """The other plates read in the same photo, or in the same video at the same time (within `window_s` seconds),
    for the vehicle's latest 500 sightings, the most often together first. 400 `plate_text_off`."""
    try:
        return await sightings.vehicle_together(session, current_project_id(), vehicle_id, q)
    except CursorError as exc:
        raise _bad_cursor(exc) from exc


@router.get(
    '/library/vehicles/{vehicle_id}/nearby',
    response_model=VehicleNearby,
    dependencies=_LIBRARY,
    tags=[TAG],
)
async def get_vehicle_nearby(
    vehicle_id: VehicleIdP, session: DbSessionDep, q: Annotated[VehicleNearbyQuery, Query()]
) -> VehicleNearby:
    """The other plates read within `radius_m` metres of the vehicle's latest 200 places, in photos and videos,
    the plate seen at the most of those places first. 400 `plate_text_off`."""
    try:
        return await sightings.vehicle_nearby(session, current_project_id(), vehicle_id, q)
    except CursorError as exc:
        raise _bad_cursor(exc) from exc
