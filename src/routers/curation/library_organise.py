"""The library's organizing acts: marks, trash, restore, the trash list and the operations list.

Thin adapters over :mod:`src.services.library`. One request is one operation; a large one answers a
job id. Every route needs the bound project to be a library (``require_library``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.db.queries.item_filter import FilterNotMovedError
from src.routers.curation._common import router
from src.schemas.curation.library_metadata import (
    LibraryOperations,
    MetadataOpResponse,
    OperationDetail,
    OperationsQuery,
)
from src.schemas.curation.library_organise import (
    AnnotationsRequest,
    LibraryOpResponse,
    PageQuery,
    TrashQuery,
    TrashRequest,
)
from src.schemas.curation.library_trash import TrashEmptyRequest, TrashEmptyResponse, TrashPage
from src.services.curation.list_cursor import CursorError
from src.services.library import media_trash, operations, trash
from src.services.library.annotations import (
    PhotoAct,
    annotate_act,
    restore_act,
    run_photo_act,
    trash_act,
)
from src.services.library.scope import require_library


LibraryGuard = Depends(require_library)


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
async def annotate_photos(
    request: AnnotationsRequest, _job_key: JobStartKey = None
) -> LibraryOpResponse:
    """Set favorite, pick, archive or hidden on a selection, as one operation. A photo already at
    the asked value is left alone. More than 200 photos run as a job (`job_id`)."""
    try:
        act = annotate_act(request.set_)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return await _act(act, request)


@router.post('/library/photos/trash', response_model=LibraryOpResponse, dependencies=[LibraryGuard])
async def trash_photos(request: TrashRequest, _job_key: JobStartKey = None) -> LibraryOpResponse:
    """Move a selection to the trash, as one operation."""
    return await _act(trash_act(), request)


@router.post(
    '/library/photos/restore', response_model=LibraryOpResponse, dependencies=[LibraryGuard]
)
async def restore_photos(request: TrashRequest, _job_key: JobStartKey = None) -> LibraryOpResponse:
    """Move a selection out of the trash, as one operation."""
    return await _act(restore_act(), request)


@router.get('/library/trash', response_model=TrashPage, dependencies=[LibraryGuard])
async def list_trash(session: DbSessionDep, page: Annotated[TrashQuery, Query()]) -> TrashPage:
    """The trash of one kind (`kind`: photo or track; photo by default, and a video is a photo), newest
    trashed first, with the days each row has left and the number of trashed tracks for the tabs."""
    try:
        return await media_trash.list_trash_by_kind(
            session, current_project_id(), page.kind, cursor=page.cursor, limit=page.limit
        )
    except CursorError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post('/library/trash/empty', response_model=TrashEmptyResponse, dependencies=[LibraryGuard])
async def empty_trash(
    request: TrashEmptyRequest, _job_key: JobStartKey = None
) -> TrashEmptyResponse:
    """Erase everything in the trash for good: photos, videos and GPS tracks. A dry run answers the
    counts and the copies a trained model keeps; the real call needs `confirm_count` (photos plus videos
    plus tracks; 409 when the trash changed) and starts a job."""
    try:
        return await trash.empty_trash(
            current_project_id(), dry_run=request.dry_run, confirm_count=request.confirm_count
        )
    except trash.TrashChangedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get('/library/operations', response_model=LibraryOperations, dependencies=[LibraryGuard])
async def list_operations(
    session: DbSessionDep, page: Annotated[OperationsQuery, Query()]
) -> LibraryOperations:
    """The library's operations, newest first, each with its served sentence. `kinds` (repeat it)
    keeps only those kinds; `mine` keeps only the ones the caller wrote a change for."""
    try:
        return await operations.list_operations(
            session,
            current_project_id(),
            cursor=page.cursor,
            limit=page.limit,
            kinds=page.kinds,
            mine=page.mine,
        )
    except (CursorError, operations.NotAPersonError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get(
    '/library/operations/{op_id}', response_model=OperationDetail, dependencies=[LibraryGuard]
)
async def get_operation(
    op_id: str, session: DbSessionDep, page: Annotated[PageQuery, Query()]
) -> OperationDetail:
    """One operation of this library with a page of the photos it touched, each as a grid tile.
    An operation of another project, or one that is not listed, is a 404."""
    try:
        return await operations.operation_detail(
            session, current_project_id(), op_id, cursor=page.cursor, limit=page.limit
        )
    except operations.OperationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f'no library operation {op_id}') from exc
    except CursorError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    '/library/operations/{op_id}/undo',
    response_model=MetadataOpResponse,
    dependencies=[LibraryGuard],
)
async def undo_operation(op_id: str, _job_key: JobStartKey = None) -> MetadataOpResponse:
    """Undo one library operation: its claims are withdrawn, a later change to the same photo is
    kept. An operation already undone answers `n_media` 0."""
    try:
        return await operations.undo_operation(current_project_id(), op_id)
    except operations.OperationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f'no library operation {op_id}') from exc
    except operations.OperationBusyError as exc:
        raise HTTPException(status_code=409, detail='the operation is still being written') from exc
