"""Curation router sub-module: the library's vehicles, the photos grouped by the plate text read in them.

- ``GET {L}/vehicles``                            the vehicles, most photos first or most recently seen first
- ``GET {L}/vehicles/{vehicle_id}``               one vehicle
- ``GET {L}/vehicles/{vehicle_id}/photos``        the photos holding it, each with the reading's box

Thin adapters over :mod:`src.services.library.vehicles`; ``{L}`` is ``/library`` of a library project. Every
route answers 400 ``identity_text_off`` while plate reading is off for the library.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Path, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.schemas.curation.library_vehicles import (
    Vehicle,
    VehiclePage,
    VehiclePhotos,
    VehiclePhotosQuery,
    VehiclesQuery,
)
from src.services.curation.list_cursor import CursorError
from src.services.library import vehicles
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
    """The vehicles of the library, one per plate text as the search folds it (`ABC-123` is `ABC123`): the
    photo count, the first and last time seen and the cover photo with the clearest reading. `q` finds plate
    texts exactly, by a fragment, or with up to two wrong characters. 400 `identity_text_off` while plate
    reading is off, `text_too_short` or `fuzzy_not_supported` for a `q` the search cannot take."""
    try:
        return await vehicles.list_vehicles(session, current_project_id(), q)
    except CursorError as exc:
        raise _bad_cursor(exc) from exc


@router.get(
    '/library/vehicles/{vehicle_id}', response_model=Vehicle, dependencies=_LIBRARY, tags=[TAG]
)
async def get_vehicle(vehicle_id: VehicleIdP, session: DbSessionDep) -> Vehicle:
    """One vehicle. 400 `identity_text_off` while plate reading is off; 404 `vehicle_not_found` when no
    visible photo holds the plate."""
    return await vehicles.get_vehicle(session, current_project_id(), vehicle_id)


@router.get(
    '/library/vehicles/{vehicle_id}/photos',
    response_model=VehiclePhotos,
    dependencies=_LIBRARY,
    tags=[TAG],
)
async def get_vehicle_photos(
    vehicle_id: VehicleIdP, session: DbSessionDep, q: Annotated[VehiclePhotosQuery, Query()]
) -> VehiclePhotos:
    """The photos holding the plate in the library's timeline order (newest first, keyset paged), each with
    its tile and the reading of the plate in it with its box in the photo. 400 `identity_text_off`."""
    try:
        return await vehicles.vehicle_photos(session, current_project_id(), vehicle_id, q)
    except CursorError as exc:
        raise _bad_cursor(exc) from exc
