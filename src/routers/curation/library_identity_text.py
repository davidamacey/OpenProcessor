"""Curation router sub-module: a library photo's plate readings (``{L}`` is ``/library`` of a project).

- ``GET {L}/photos/{image_id}/identity_text``                 the photo's readings
- ``PUT {L}/photos/{image_id}/identity_text/{box_id}``        correct the text of one
- ``DELETE {L}/photos/{image_id}/identity_text/{box_id}``     "not a plate": reject the box
- ``POST {L}/photos/{image_id}/identity_text``                draw a plate the detector missed
- ``GET {L}/identity_text/estimate``                          the photos plate reading would look at
- ``POST {L}/identity_text/purge``                            remove every stored reading (reading off)

Thin adapters over :mod:`src.services.library.identity_text`. The people a library serves see and edit
the readings of their photos; a share carries them only through its own switch. Every route answers
400 ``identity_text_off`` while the library's effective mode is ``off``. A box id is unique only inside
its vehicle, so the edit routes take the ``vehicle_item`` the reading names.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any

from fastapi import Depends, HTTPException, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.db.session import project_tx
from src.domain.region_boxes import RegionBoxWriteError
from src.domain.typed_plate_text import TypedTextError
from src.routers.curation._api_error import identity_text_off_error
from src.routers.curation._common import router
from src.schemas.curation.library_photo_identity_text import (
    IdentityTextCorrection,
    IdentityTextDraw,
    IdentityTextEstimate,
    IdentityTextPurge,
    PhotoIdentityTextReadings,
    PlateReadingErrorDetail,
)
from src.services.curation.identity_text_mode import IdentityTextOffError
from src.services.curation.image_serving import find_photo
from src.services.library import (
    identity_text as served,
    identity_text_estimate,
    identity_text_remove,
)
from src.services.library.scope import require_library


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


TAG = 'Library plate text'
_LIBRARY = [Depends(require_library)]
_ERRORS: dict[int | str, dict[str, Any]] = {
    400: {'model': PlateReadingErrorDetail},
    404: {'model': PlateReadingErrorDetail},
    422: {'model': PlateReadingErrorDetail},
}
VehicleItemQ = Annotated[
    str, Query(min_length=1, max_length=64, description='The vehicle the reading names.')
]


def _refusal(status: int, error: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={'error': error, 'message': message})


def _refused(exc: Exception) -> HTTPException:
    """The answer for one of :data:`_REFUSALS`."""
    if isinstance(exc, IdentityTextOffError):
        return identity_text_off_error(exc)
    if isinstance(exc, TypedTextError):
        return _refusal(422, exc.code, str(exc))
    if isinstance(exc, served.OutsideVehicleError):
        return _refusal(422, 'box_outside_vehicle', str(exc))
    if isinstance(exc, RegionBoxWriteError):
        return _refusal(422, 'box_outside_vehicle', str(exc))
    if isinstance(exc, identity_text_remove.StillOnError):
        return _refusal(409, 'identity_text_still_on', str(exc))
    if isinstance(exc, served.VehicleNotFoundError):
        return _refusal(404, 'vehicle_not_found', f'no such vehicle in the photo: {exc}')
    return _refusal(404, 'reading_not_found', f'no such plate reading: {exc}')


_REFUSALS = (
    IdentityTextOffError,
    TypedTextError,
    served.OutsideVehicleError,
    RegionBoxWriteError,
    served.VehicleNotFoundError,
    served.ReadingNotFoundError,
    identity_text_remove.StillOnError,
)


async def _answer(
    session: AsyncSession, image_id: str, photo_key: int
) -> PhotoIdentityTextReadings:
    project = current_project_id()
    async with project_tx(session, project):
        return await served.read_readings(session, project, image_id, photo_key)


@router.get(
    '/library/photos/{image_id}/identity_text',
    response_model=PhotoIdentityTextReadings,
    dependencies=_LIBRARY,
    tags=[TAG],
    responses=_ERRORS,
)
async def get_photo_identity_text(
    image_id: str, session: DbSessionDep
) -> PhotoIdentityTextReadings:
    """The plate readings of the photo, each with its box in the photo, its text, how sure the readers
    are (`agreement`, and both texts when they disagree) and whether a person typed it. 400
    `identity_text_off` while plate reading is off for the library; 404 for a photo it does not hold."""
    found = await find_photo(session, current_project_id(), image_id)
    try:
        return await _answer(session, image_id, found.photo_key)
    except _REFUSALS as exc:
        raise _refused(exc) from exc


@router.put(
    '/library/photos/{image_id}/identity_text/{box_id}',
    response_model=PhotoIdentityTextReadings,
    dependencies=_LIBRARY,
    tags=[TAG],
    responses=_ERRORS,
)
async def put_photo_identity_text(
    image_id: str,
    box_id: str,
    vehicle_item: VehicleItemQ,
    body: IdentityTextCorrection,
    session: DbSessionDep,
) -> PhotoIdentityTextReadings:
    """Correct the text of one plate, or take one reader's text when they disagree. The person's text
    is final: a later automatic reading never replaces it. Answers the photo's readings. 400
    `identity_text_off`; 404 `reading_not_found`; 422 `text_charset` or `text_length`."""
    found = await find_photo(session, current_project_id(), image_id)
    try:
        await served.correct(
            session, current_project_id(), found.photo_key, vehicle_item, box_id, body.text
        )
        return await _answer(session, image_id, found.photo_key)
    except _REFUSALS as exc:
        raise _refused(exc) from exc


@router.delete(
    '/library/photos/{image_id}/identity_text/{box_id}',
    response_model=PhotoIdentityTextReadings,
    dependencies=_LIBRARY,
    tags=[TAG],
    responses=_ERRORS,
)
async def delete_photo_identity_text(
    image_id: str, box_id: str, vehicle_item: VehicleItemQ, session: DbSessionDep
) -> PhotoIdentityTextReadings:
    """ "Not a plate": reject the box. The reading goes and no later pass makes the box again. Answers
    the photo's readings. 400 `identity_text_off`; 404 `reading_not_found`."""
    found = await find_photo(session, current_project_id(), image_id)
    try:
        await served.reject(session, current_project_id(), found.photo_key, vehicle_item, box_id)
        return await _answer(session, image_id, found.photo_key)
    except _REFUSALS as exc:
        raise _refused(exc) from exc


@router.post(
    '/library/photos/{image_id}/identity_text',
    response_model=PhotoIdentityTextReadings,
    dependencies=_LIBRARY,
    tags=[TAG],
    responses=_ERRORS,
)
async def post_photo_identity_text(
    image_id: str, body: IdentityTextDraw, session: DbSessionDep
) -> PhotoIdentityTextReadings:
    """Draw a plate the detector missed, with its text. Answers the photo's readings. 400
    `identity_text_off`; 422 `box_outside_vehicle` (the box lies inside no vehicle of the photo),
    `text_charset` or `text_length`."""
    found = await find_photo(session, current_project_id(), image_id)
    try:
        await served.draw(
            session,
            current_project_id(),
            found.photo_key,
            body.bbox_norm,
            body.text,
        )
        return await _answer(session, image_id, found.photo_key)
    except _REFUSALS as exc:
        raise _refused(exc) from exc


@router.get(
    '/library/identity_text/estimate',
    response_model=IdentityTextEstimate,
    dependencies=_LIBRARY,
    tags=[TAG],
)
async def get_identity_text_estimate(session: DbSessionDep) -> IdentityTextEstimate:
    """How many photos of the library hold a vehicle large enough for a plate to be read: the photos the
    reading pass would search. Shown before plate reading is turned on; a count, never a text."""
    return await identity_text_estimate.estimate(session, current_project_id())


@router.post(
    '/library/identity_text/purge',
    response_model=IdentityTextPurge,
    status_code=202,
    dependencies=_LIBRARY,
    tags=[TAG],
    responses={409: {'model': PlateReadingErrorDetail}},
)
async def post_identity_text_purge(
    session: DbSessionDep, _job_key: JobStartKey = None
) -> IdentityTextPurge:
    """Remove every stored plate reading of the library, the ones a person typed included; the photos stay.
    Plate reading must be off first (409 `identity_text_still_on`); 409 `job_busy` while another text job
    runs. Takes an `Idempotency-Key`; answers the job."""
    try:
        return await identity_text_remove.remove_all(session, current_project_id())
    except _REFUSALS as exc:
        raise _refused(exc) from exc
