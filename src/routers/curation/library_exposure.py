"""Curation router sub-module: the viewer's beacon (``{L}`` is ``/library`` of a project).

``POST {L}/photos/viewed`` takes at most 200 photo ids the viewer showed and answers 204. A thin adapter
over :mod:`src.services.library.exposure`; every route needs a library project (409 ``project_not_library``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Body, Depends, Response

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers._read_only import TELEMETRY_POST
from src.routers.curation._common import router
from src.schemas.curation.library_today import PhotosViewedRequest
from src.services.library import exposure
from src.services.library.scope import require_library


ViewedBody = Annotated[PhotosViewedRequest, Body()]


@router.post(
    '/library/photos/viewed',
    status_code=204,
    response_class=Response,
    tags=['Library'],
    dependencies=[Depends(require_library)],
    openapi_extra=TELEMETRY_POST,
)
async def photos_viewed(session: DbSessionDep, body: ViewedBody) -> Response:
    """The viewer opened these photos (at most 200). Photos the library does not hold, or does not show
    (trash, hidden, archived, or left out by a rule), are ignored. The record stays on the host."""
    await exposure.photos_viewed(session, current_project_id(), body.image_ids)
    return Response(status_code=204)
