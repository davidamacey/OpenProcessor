"""Curation router sub-module: stacks of near-copies and assisted culling (``{L}`` is ``/library``).

``GET {L}/stacks`` lists the stacks, ``GET {L}/stacks/{group_id}`` opens one with its members best first
and why, ``POST .../top`` is a person's pick, ``POST .../keep_top`` trashes the other photos in one
operation the library's undo takes back, ``POST {L}/stacks`` makes a stack by hand and
``DELETE {L}/stacks/{group_id}`` breaks one. Thin adapters over :mod:`src.services.library.stacks`; every
route needs a library project (409 ``project_not_library``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.db.queries.item_filter import FilterNotMovedError
from src.routers.curation._common import router
from src.routers.curation._cursor_params import cursor_refused
from src.schemas.curation.library_curate import (
    Stack,
    StackKeepTopRequest,
    StackMakeRequest,
    Stacks,
    StacksQuery,
    StackTopRequest,
)
from src.schemas.curation.library_organise import LibraryOpResponse
from src.services.curation.list_cursor import CursorError
from src.services.library import stacks
from src.services.library.scope import require_library


TAG = 'Library stacks'
LIBRARY = [Depends(require_library)]


@router.get('/library/stacks', response_model=Stacks, tags=[TAG], dependencies=LIBRARY)
async def list_stacks(session: DbSessionDep, q: Annotated[StacksQuery, Query()]) -> Stacks:
    """The stacks of exact copies and near-copies that hold two photos the filter keeps, largest
    first, each with the photo that stands for it (a person's pick, else the best) and how many of its
    photos are shown."""
    try:
        return await stacks.list_stacks(session, current_project_id(), q)
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    except (ValueError, FilterNotMovedError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get('/library/stacks/{group_id}', response_model=Stack, tags=[TAG], dependencies=LIBRARY)
async def get_stack(session: DbSessionDep, group_id: str) -> Stack:
    """One stack: its members best first with each one's score, the share each tier gave it and the
    reasons it ranks there; `revision` is what an edit is made against. 404 for a stack the current
    duplicate run does not hold."""
    return await stacks.get_stack(session, current_project_id(), group_id)


@router.post(
    '/library/stacks/{group_id}/top', response_model=Stack, tags=[TAG], dependencies=LIBRARY
)
async def set_stack_top(session: DbSessionDep, group_id: str, body: StackTopRequest) -> Stack:
    """The person's pick of the top, which every re-run keeps; the earlier pick is withdrawn. 409
    `revision_conflict` when the stack changed since it was read, 422 for a photo not in the stack."""
    return await stacks.set_top(session, current_project_id(), group_id, body)


@router.post(
    '/library/stacks/{group_id}/keep_top',
    response_model=LibraryOpResponse,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def keep_stack_top(
    session: DbSessionDep, group_id: str, body: StackKeepTopRequest, _job_key: JobStartKey = None
) -> LibraryOpResponse:
    """Move the other photos of the stack to the trash as one operation (`op_id` undoes it); no source
    file is touched. `dry_run` counts them."""
    return await stacks.keep_top(session, current_project_id(), group_id, body)


@router.post('/library/stacks', response_model=Stack, tags=[TAG], dependencies=LIBRARY)
async def make_stack(session: DbSessionDep, body: StackMakeRequest) -> Stack:
    """The named photos are one stack, at once and under a new id; the next duplicate run keeps it.
    One operation of the library's operations list. 409 `no_image_run` before the first duplicate run."""
    return await stacks.make_stack(session, current_project_id(), body)


@router.delete(
    '/library/stacks/{group_id}', response_model=LibraryOpResponse, tags=[TAG], dependencies=LIBRARY
)
async def unstack(
    session: DbSessionDep, group_id: str, _job_key: JobStartKey = None
) -> LibraryOpResponse:
    """Break the stack: its photos are never grouped together again by a duplicate run. One operation
    (`op_id` undoes it). 422 `stack_too_large` for a stack of more than 30 photos."""
    return await stacks.unstack(session, current_project_id(), group_id)
