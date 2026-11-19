"""Curation router sub-module — a class's crops."""

from __future__ import annotations

from fastapi import Query
from fastapi.responses import JSONResponse

from src.core.db_session import DbSessionDep
from src.domain.item_filter import ItemFilter
from src.routers.curation._common import OpenSearchDep, router
from src.routers.curation._crop_params import CropBrowse
from src.routers.curation._cursor_params import CursorQ
from src.routers.curation._item_models import CropsPageResponse
from src.routers.curation.crops_list import list_crops


@router.get(
    '/classes/{class_id}/crops',
    response_model=None,
    responses={200: {'model': CropsPageResponse}},
)
async def class_crops(
    class_id: int,
    opensearch: OpenSearchDep,
    session: DbSessionDep,
    cursor: CursorQ = None,
    limit: int = Query(50, ge=1, le=500),
    include_test: bool = False,
) -> JSONResponse:
    """Crops in a single class."""
    return await list_crops(
        opensearch=opensearch,
        session=session,
        item_filter=ItemFilter(class_id=class_id),
        browse=CropBrowse(include_test=include_test),
        cursor=cursor,
        limit=limit,
    )
