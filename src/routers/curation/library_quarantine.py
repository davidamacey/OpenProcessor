"""Curation router sub-module: the quarantine page of a library (``{L}`` is ``/library``).

``GET {L}/quarantine`` lists the folder originals that emptying the trash moved aside instead of leaving
them where they were, newest first. ``POST {L}/quarantine/restore`` puts files back and brings their
photos back in. Thin adapters over :mod:`src.services.library.quarantine`; every route needs a library
project (409 ``project_not_library``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Query

from src.clients.photo_path_errors import PhotoPathCallError, PhotoPathUnavailableError
from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.schemas.curation.library_organise import DEFAULT_PAGE, MAX_PAGE, LibraryOpResponse
from src.schemas.curation.library_tidy import Quarantine, QuarantineRestoreRequest
from src.services.curation.list_cursor import CursorError
from src.services.library import quarantine
from src.services.library.scope import require_library


TAG = 'Library quarantine'
LIBRARY = [Depends(require_library)]


@router.get('/library/quarantine', response_model=Quarantine, tags=[TAG], dependencies=LIBRARY)
async def list_library_quarantine(
    session: DbSessionDep,
    cursor: CursorQ = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = DEFAULT_PAGE,
) -> Quarantine:
    """The files moved into quarantine, newest first, each with its source, path, size and date and, after
    `quarantine_days`, the state "ready for you to delete" (the product never deletes them), and the
    moves that were refused."""
    try:
        return await quarantine.list_quarantine(
            session, current_project_id(), cursor=cursor, limit=limit
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@router.post(
    '/library/quarantine/restore',
    response_model=LibraryOpResponse,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def restore_library_quarantine(
    body: QuarantineRestoreRequest, _job_key: JobStartKey = None
) -> LibraryOpResponse:
    """Put quarantined files back where they were (the same bytes, checked by SHA-256) and bring their
    photos back: each file is queued in its source and the source's run starts, so no walk is needed.
    A file that cannot move back stays in quarantine and counts under `changes.refused`."""
    try:
        return await quarantine.restore(current_project_id(), body.item_ids)
    except (PhotoPathUnavailableError, PhotoPathCallError) as exc:
        raise api_error(503, 'image_engine_unavailable', str(exc)) from exc
