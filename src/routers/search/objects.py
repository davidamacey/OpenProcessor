"""POST /search/object: object-level similarity (vehicles, people)."""

from fastapi import File, HTTPException, Query, UploadFile, status

from src.core.db_session import DbSessionDep
from src.routers.search._router import router
from src.schemas.search import ObjectSearchResponse
from src.services import core_search


@router.post(
    '/object',
    response_model=ObjectSearchResponse,
    status_code=status.HTTP_200_OK,
    summary='Object-level similarity search',
    description='Find similar objects (vehicles, people) using per-detection embeddings. '
    'Automatically routes to vehicles or people index based on detection class.',
    response_description='List of similar objects with similarity scores',
)
async def search_by_object(
    session: DbSessionDep,
    image: UploadFile = File(..., description='Query image file (JPEG/PNG)'),
    box_index: int = Query(
        0,
        ge=0,
        description='Which detected object to use as query (0-indexed)',
    ),
    top_k: int = Query(
        10,
        ge=1,
        le=100,
        description='Maximum number of results to return',
    ),
    min_score: float = Query(
        0.0,
        ge=0.0,
        le=1.0,
        description='Minimum cosine similarity; 0 keeps every hit and top_k decides',
    ),
    class_filter: list[int] | None = Query(
        None,
        description='Filter by COCO class IDs [2=car, 3=motorcycle, 5=bus, 7=truck, 8=boat]',
    ),
) -> ObjectSearchResponse:
    """
    Find similar objects using per-detection crop embeddings.

    Pipeline:
    1. Run YOLO detection on query image
    2. Take the crop embedding of the selected detection box
    3. Search the item vectors of the core library among the items of the same category:
       - Vehicles (car, truck, motorcycle, bus, boat)
       - People
       - Other classes -> 422 object_class_not_indexed (the whole-photo vectors are not
         object vectors)
    4. Return top-k results

    Use cases:
    - Find similar vehicles ("red sports cars like this one")
    - Find people with similar appearance (clothing, pose)
    - Object-level reverse search

    Supported categories:
    - Vehicles: car (2), motorcycle (3), bus (5), truck (7), boat (8)
    - People: person (0)

    Args:
        image: Query image file containing objects (JPEG/PNG)
        box_index: Which detected object to use as query (0 = first/most confident)
        top_k: Maximum number of results to return (1-100)
        min_score: Minimum cosine similarity (0.0-1.0, default 0.0)
        class_filter: Optional filter by COCO class IDs

    Returns:
        ObjectSearchResponse with query object info and similar objects.

    Raises:
        HTTPException 400: No objects detected or invalid box_index
        HTTPException 422: The detected class has no per-object index (object_class_not_indexed)
    """
    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Empty image file')
    return await core_search.search_by_object(
        session, image_bytes, box_index, top_k, min_score, class_filter
    )
