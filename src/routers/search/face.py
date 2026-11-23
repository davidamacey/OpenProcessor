"""POST /search/face: face similarity search."""

from fastapi import Depends, File, HTTPException, Query, UploadFile, status

from src.config.faces import require_faces
from src.core.db_session import DbSessionDep
from src.routers.search._router import router
from src.schemas.search import FaceSearchResponse
from src.services import core_search


@router.post(
    '/face',
    dependencies=[Depends(require_faces)],
    response_model=FaceSearchResponse,
    status_code=status.HTTP_200_OK,
    summary='Face similarity search',
    description='Find similar faces using ArcFace embeddings. '
    'Detects faces in the query image and searches the face index.',
    response_description='List of similar faces with identity scores',
)
async def search_by_face(
    session: DbSessionDep,
    image: UploadFile = File(..., description='Query image file with face (JPEG/PNG)'),
    face_index: int = Query(
        0,
        ge=0,
        description='Which detected face to use as query (0-indexed)',
    ),
    top_k: int = Query(
        10,
        ge=1,
        le=100,
        description='Maximum number of results to return',
    ),
    min_score: float = Query(
        0.7,
        ge=0.0,
        le=1.0,
        description='Minimum similarity score (0.7 recommended for identity matching)',
    ),
) -> FaceSearchResponse:
    """
    Find similar faces using ArcFace identity embeddings.

    Pipeline:
    1. Detect faces in query image using SCRFD
    2. Extract ArcFace 512-dim embedding for selected face
    3. Nearest-neighbour search over the face vectors of the core library
    4. Return top-k faces above min_score threshold

    Use cases:
    - Find all photos of a specific person
    - Face identification (1:N matching)
    - Photo organization by face

    Threshold guidelines:
    - 0.7+: High confidence identity match
    - 0.6: Balanced precision/recall
    - 0.5: More permissive (may include siblings/lookalikes)

    Args:
        image: Query image file containing a face (JPEG/PNG)
        face_index: Which detected face to use as query (0 = most confident)
        top_k: Maximum number of results to return (1-100)
        min_score: Minimum similarity score threshold (0.7 recommended)

    Returns:
        FaceSearchResponse with query face info and similar faces.

    Raises:
        HTTPException 400: No faces detected or invalid face_index
    """
    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Empty image file')
    return await core_search.search_by_face(session, image_bytes, face_index, top_k, min_score)
