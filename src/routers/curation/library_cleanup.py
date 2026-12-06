"""Curation router sub-module: the clean-up page (``{L}`` is ``/library``).

``GET {L}/cleanup`` serves the five categories (count, bytes, what emptying the trash frees and what
quarantine only moves, the served sentence and the filter that opens each list);
``GET {L}/cleanup/duplicate_files`` pages the files on the watched folders that repeat a stored photo;
``POST {L}/cleanup/merge`` keeps the best of each stack of near copies and merges the rest into it.
Thin adapters over :mod:`src.services.library.cleanup` and :mod:`src.services.library.cleanup_merge`; every route needs a library project (409
``project_not_library``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.routers.curation._common import router
from src.routers.curation._cursor_params import cursor_refused
from src.schemas.curation.library_organise import DEFAULT_PAGE, MAX_PAGE
from src.schemas.curation.library_tidy import (
    Cleanup,
    CleanupMergeRequest,
    CleanupMergeResult,
    DuplicateFiles,
)
from src.services.curation.list_cursor import CursorError
from src.services.library import cleanup, cleanup_merge
from src.services.library.scope import require_library


TAG = 'Library clean-up'
LIBRARY = [Depends(require_library)]


@router.get('/library/cleanup', response_model=Cleanup, tags=[TAG], dependencies=LIBRARY)
async def get_cleanup(session: DbSessionDep) -> Cleanup:
    """The clean-up categories in the order the page shows them: files on the folders that repeat a
    photo, near copies that are not the best of their stack, screenshots and documents, blurry photos
    and large videos. Each count stops at the list cap; a count that ran over its budget is
    `count_unknown`."""
    return await cleanup.get_cleanup(session, current_project_id())


@router.get(
    '/library/cleanup/duplicate_files',
    response_model=DuplicateFiles,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def list_duplicate_files(
    session: DbSessionDep,
    cursor: Annotated[
        str | None, Query(description='The `next_cursor` of the previous page.')
    ] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = DEFAULT_PAGE,
) -> DuplicateFiles:
    """Files on the watched folders that repeat a photo stored from another file, by source, photo and
    file. The product never removes them. 400 `cursor_refused` for a cursor this list did not serve."""
    try:
        return await cleanup.duplicate_files(
            session, current_project_id(), cursor=cursor, limit=limit
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@router.post(
    '/library/cleanup/merge', response_model=CleanupMergeResult, tags=[TAG], dependencies=LIBRARY
)
async def merge_near_copies(
    body: CleanupMergeRequest, _job_key: JobStartKey = None
) -> CleanupMergeResult:
    """Keep the best photo of each named stack of near copies (or of all of them): it takes the others'
    albums, keywords, favorite, captions and agreed place, and they go to the trash, as one operation
    (`op_id` undoes it). A stack a trained model used, in the test holdout, holding a pick on another
    photo or held by another change is left whole and listed with its reason. `dry_run` changes
    nothing; more than 200 stacks run as a job (`job_id`; 409 `job_busy` while one runs)."""
    return await cleanup_merge.merge(current_project_id(), body)
