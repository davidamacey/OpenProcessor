"""The library's organising acts: marks, trash, restore, the trash list and the operations list.

Thin adapters over :mod:`src.services.library`. One request is one operation; a large one answers a
job id. Every route needs the bound project to be a library (``require_library``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.db.queries.item_filter import FilterNotMovedError
from src.routers.curation._common import router
from src.schemas.curation.library_metadata import LibraryOperations, MetadataOpResponse
from src.schemas.curation.library_organise import (
    DEFAULT_PAGE,
    MAX_PAGE,
    AnnotationsRequest,
    LibraryOpResponse,
    TrashPage,
    TrashRequest,
)
from src.services.curation.list_cursor import CursorError
from src.services.library import operations, trash
from src.services.library.annotations import (
    PhotoAct,
    annotate_act,
    restore_act,
    run_photo_act,
    trash_act,
)
from src.services.library.scope import require_library


LibraryGuard = Depends(require_library)
Cursor = Annotated[str | None, Query(description='The `next_cursor` of the previous page.')]
Limit = Annotated[int, Query(ge=1, le=MAX_PAGE)]


async def _act(act: PhotoAct, request: AnnotationsRequest | TrashRequest) -> LibraryOpResponse:
    try:
        return await run_photo_act(
            current_project_id(), act, request.selection, dry=request.dry_run
        )
    except (ValueError, FilterNotMovedError, CursorError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    '/library/photos/annotations', response_model=LibraryOpResponse, dependencies=[LibraryGuard]
)
async def annotate_photos(request: AnnotationsRequest) -> LibraryOpResponse:
    """Set favourite, pick, archive or hidden on a selection, as one operation. A photo already at
    the asked value is left alone. More than 200 photos run as a job (`job_id`)."""
    try:
        act = annotate_act(request.set_)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return await _act(act, request)


@router.post('/library/photos/trash', response_model=LibraryOpResponse, dependencies=[LibraryGuard])
async def trash_photos(request: TrashRequest) -> LibraryOpResponse:
    """Move a selection to the trash, as one operation."""
    return await _act(trash_act(), request)


@router.post(
    '/library/photos/restore', response_model=LibraryOpResponse, dependencies=[LibraryGuard]
)
async def restore_photos(request: TrashRequest) -> LibraryOpResponse:
    """Move a selection out of the trash, as one operation."""
    return await _act(restore_act(), request)


@router.get('/library/trash', response_model=TrashPage, dependencies=[LibraryGuard])
async def list_trash(
    session: DbSessionDep, cursor: Cursor = None, limit: Limit = DEFAULT_PAGE
) -> TrashPage:
    """The trash, newest trashed first, with the days each photo has left."""
    try:
        return await trash.list_trash(session, current_project_id(), cursor=cursor, limit=limit)
    except CursorError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get('/library/operations', response_model=LibraryOperations, dependencies=[LibraryGuard])
async def list_operations(
    session: DbSessionDep, cursor: Cursor = None, limit: Limit = DEFAULT_PAGE
) -> LibraryOperations:
    """The library's operations, newest first, each with its served sentence."""
    try:
        return await operations.list_operations(
            session, current_project_id(), cursor=cursor, limit=limit
        )
    except CursorError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    '/library/operations/{op_id}/undo',
    response_model=MetadataOpResponse,
    dependencies=[LibraryGuard],
)
async def undo_operation(op_id: str) -> MetadataOpResponse:
    """Undo one library operation: its claims are withdrawn, a later change to the same photo is
    kept. An operation already undone answers `n_media` 0."""
    try:
        return await operations.undo_operation(current_project_id(), op_id)
    except operations.OperationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f'no library operation {op_id}') from exc
    except operations.OperationBusyError as exc:
        raise HTTPException(status_code=409, detail='the operation is still being written') from exc
