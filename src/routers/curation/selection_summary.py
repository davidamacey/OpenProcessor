"""Curation router sub-module: what a bulk action on a selection would touch."""

from __future__ import annotations

from fastapi import HTTPException

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.schemas.curation.selection import SelectionSummary
from src.services.curation.item_selection import ItemSelection, SelectionError
from src.services.curation.selection_summary import selection_summary


@router.post('/selection/summary', response_model=SelectionSummary, tags=['Selection'])
async def post_selection_summary(body: ItemSelection, session: DbSessionDep) -> SelectionSummary:
    """Detections, images, clusters, locks and classes of a selection, read from the record.
    Refused with 422 when the selection names more than the bulk-write cap."""
    try:
        return await selection_summary(session, current_project_id(), body)
    except SelectionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
