"""POST /search/face: face similarity search."""

from fastapi import Depends, File, HTTPException, Query, UploadFile, status

from src.config.faces import require_faces
from src.core.db_session import DbSessionDep
from src.domain.person_identity import AUTO_COSINE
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
        AUTO_COSINE,
        ge=0.0,
        le=1.0,
        description='Minimum ArcFace cosine (0.45 is a same-person match, 0.30 a possible one)',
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

    The score is the raw cosine of two ArcFace vectors. Threshold guidelines (the library's
    measured rule, docs/research/face_identity_eval.md):
    - 0.45+: same person (precision 0.995 on held-out identities); the default
    - 0.30 to 0.45: possibly the same person (siblings, lookalikes, poor photos)
    - below 0.30: a different person

    Args:
        image: Query image file containing a face (JPEG/PNG)
        face_index: Which detected face to use as query (0 = most confident)
        top_k: Maximum number of results to return (1-100)
        min_score: Minimum ArcFace cosine (0.0-1.0, default 0.45)

    Returns:
        FaceSearchResponse with query face info and similar faces.

    Raises:
        HTTPException 400: No faces detected or invalid face_index
    """
    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Empty image file')
    return await core_search.search_by_face(session, image_bytes, face_index, top_k, min_score)
