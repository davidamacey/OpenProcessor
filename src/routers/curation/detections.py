"""Curation router sub-module: ``GET /detections/summary``."""

from __future__ import annotations

from fastapi import HTTPException

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.db.queries.item_filter import FilterNotMovedError
from src.routers._errors import server_error
from src.routers.curation._common import router
from src.routers.curation._item_filter_params import ItemFilterQuery
from src.services.curation.detections_summary import (
    DetectionsSummary,
    NoPrimarySpaceError,
    detections_summary,
)


@router.get('/detections/summary', response_model=DetectionsSummary)
async def get_detections_summary(
    item_filter: ItemFilterQuery, session: DbSessionDep
) -> DetectionsSummary:
    """Stored detections per detector label, each with its embedding breakdown
    (embedded, not embedded and why), over the items the shared item filter
    selects (every item when no filter parameter is set), plus a
    ``suggested_reprocess`` body that embeds the missing ones."""
    try:
        return await detections_summary(session, current_project_id(), item_filter)
    except (FilterNotMovedError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except NoPrimarySpaceError as exc:
        raise server_error(409, 'the project has no primary item embedding space', exc) from exc
