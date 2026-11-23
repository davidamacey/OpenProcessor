"""
Data Retrieval Router - Query stored image data and metadata.

Provides endpoints for retrieving indexed data, statistics, and managing
stored images of the built-in ``core`` library. The duplicate group routes live in
``query_duplicates`` and are included last, as they were always registered.

Endpoints:
- GET /query/image/{image_id} - Get stored image data/metadata
- GET /query/stats - Get statistics for the five former indexes
- DELETE /query/image/{image_id} - Erase an image with everything stored for it
- GET /query/duplicates - List duplicate groups
- GET /query/duplicates/{group_id} - Get duplicate group members
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query

from src.core.db_session import DbSessionDep
from src.routers import query_duplicates
from src.routers.core_binding import bind_core
from src.schemas.query import AllIndexStatsResponse, DeleteImageResponse, ImageQueryResponse
from src.services import core_query


router = APIRouter(
    prefix='/query',
    tags=['Data Retrieval'],
)

_CORE = [Depends(bind_core)]


@router.get('/stats', response_model=AllIndexStatsResponse, dependencies=_CORE)
async def get_all_stats(session: DbSessionDep) -> AllIndexStatsResponse:
    """
    Get statistics for the five groups of stored data.

    Returns document counts and sizes for:

    - visual_search_global (whole image embeddings)
    - visual_search_vehicles (vehicle detections)
    - visual_search_people (person detections)
    - visual_search_faces (face embeddings)
    - visual_search_ocr (text content)

    A size is the logical data size of the project's rows (the summed stored size of each row, kept
    exact as rows change, never scanned); index bytes are added only for tables the project owns
    alone (its vector tables).

    Returns:
        Statistics for all five.
    """
    return await core_query.index_stats(session)


@router.get('/image/{image_id}', response_model=ImageQueryResponse, dependencies=_CORE)
async def get_image_data(
    session: DbSessionDep,
    image_id: Annotated[str, Path(description='Image identifier')],
    include_embedding: Annotated[bool, Query(description='Include the frame embedding')] = False,
) -> ImageQueryResponse:
    """
    Get stored data and metadata for an image.

    Retrieves what is stored for an image:
    - Global metadata (dimensions, hash, timestamps)
    - Detection counts (objects, faces, vehicles, people)
    - Whether text was read from it

    Args:
        image_id: Image identifier (the one sent at ingest, else the content id)
        include_embedding: Include the frame embedding

    Returns:
        Image metadata and indexed data summary.
    """
    return await core_query.image_data(session, image_id, include_embedding=include_embedding)


@router.delete('/image/{image_id}', response_model=DeleteImageResponse, dependencies=_CORE)
async def delete_image(
    session: DbSessionDep,
    image_id: Annotated[str, Path(description='Image identifier to delete')],
) -> DeleteImageResponse:
    """
    Erase an image and everything stored for it.

    The photo, its detections, faces, text, vectors and files are erased inside the request (one
    bounded chunk); 409 ``job_busy`` while another erase of the library runs, 504 when the chunk
    did not finish in its time budget (a worker finishes it).

    This is a permanent operation.

    Args:
        image_id: Image identifier to delete

    Returns:
        Deletion summary.
    """
    return await core_query.delete_image(session, image_id)


router.include_router(query_duplicates.router)
