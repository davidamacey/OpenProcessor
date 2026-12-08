"""Curation router sub-module: assisted culling (``{L}`` is ``/library``).

``GET`` and ``PUT {L}/culling/profile`` read and save the library's profile, ``GET {L}/culling/suggestions``
lists the picks and rejects culling suggests with their reasons, and ``POST {L}/culling/apply`` writes the
ones a person accepts. Thin adapters over :mod:`src.services.library.culling`; every route needs a library
project (409 ``project_not_library``). Nothing is applied without a person.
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
    CullingApplyRequest,
    CullingProfile,
    CullingProfilePut,
    CullingSuggestions,
    CullingSuggestionsQuery,
)
from src.schemas.curation.library_organise import LibraryOpResponse
from src.services.curation.list_cursor import CursorError
from src.services.library import culling
from src.services.library.scope import require_library


TAG = 'Library culling'
LIBRARY = [Depends(require_library)]


@router.get(
    '/library/culling/profile', response_model=CullingProfile, tags=[TAG], dependencies=LIBRARY
)
async def get_culling_profile(session: DbSessionDep) -> CullingProfile:
    """The library's culling profile (the defaults at revision 0 until it is saved): the cut-offs, the
    weight of each tier of the best pick (0 turns a tier off) and the JSON Schema that says what each
    key means."""
    return await culling.get_profile(session, current_project_id())


@router.put(
    '/library/culling/profile', response_model=CullingProfile, tags=[TAG], dependencies=LIBRARY
)
async def put_culling_profile(session: DbSessionDep, body: CullingProfilePut) -> CullingProfile:
    """Save the profile as a new revision (`expected_revision` 0 creates it; 409 `revision_conflict` on
    a stale one, 422 `validation_failed` for a key or value the schema refuses). The best pick of
    every stack is ranked again in the background under the new weights."""
    return await culling.put_profile(session, current_project_id(), body)


@router.get(
    '/library/culling/suggestions',
    response_model=CullingSuggestions,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def culling_suggestions(
    session: DbSessionDep, q: Annotated[CullingSuggestionsQuery, Query()]
) -> CullingSuggestions:
    """The photos of the filter that have no pick mark and that culling suggests as a pick or a
    reject, each with its reasons and the values measured. Nothing is applied. `counts` are those of the
    page; the list is not counted."""
    try:
        return await culling.suggestions(session, current_project_id(), q)
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    except (ValueError, FilterNotMovedError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    '/library/culling/apply', response_model=LibraryOpResponse, tags=[TAG], dependencies=LIBRARY
)
async def apply_culling(
    body: CullingApplyRequest, _job_key: JobStartKey = None
) -> LibraryOpResponse:
    """Mark the suggested picks and rejects among the selected photos, as one operation (`op_id`
    undoes it). A photo that already has a mark is left as it is. `dry_run` counts what would change. At
    most 200 photos at a time (422 otherwise)."""
    try:
        return await culling.apply(current_project_id(), body)
    except (ValueError, FilterNotMovedError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
