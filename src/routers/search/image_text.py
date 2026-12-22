"""POST /search/image and POST /search/text: image-to-image and text-to-image search."""

from fastapi import File, HTTPException, Query, UploadFile, status

from src.core.db_session import DbSessionDep
from src.routers.search._router import router
from src.schemas.search import SearchResponse
from src.services import core_search


@router.post(
    '/image',
    response_model=SearchResponse,
    status_code=status.HTTP_200_OK,
    summary='Image-to-image similarity search',
    description='Find visually similar images using the core encoder embeddings. '
    'Encodes the query image and searches the global visual search index.',
    response_description='List of similar images with similarity scores',
)
async def search_by_image(
    session: DbSessionDep,
    image: UploadFile = File(..., description='Query image file (JPEG/PNG)'),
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
) -> SearchResponse:
    """
    Find visually similar images using the core encoder's global embeddings.

    Pipeline:
    1. Encode the query image via the core image encoder (OP_CORE_ENCODER)
    2. Nearest-neighbor search over the frame vectors of the core library
    3. Return top-k results above min_score threshold

    Use cases:
    - Find similar scenes or compositions
    - Discover related images in a collection
    - Reverse image search

    Args:
        image: Query image file (JPEG/PNG)
        top_k: Maximum number of results to return (1-100)
        min_score: Minimum cosine similarity (0.0-1.0, default 0.0)

    Returns:
        SearchResponse with similar images ordered by similarity score.

    Raises:
        HTTPException 400: Empty or invalid image file
        409 encoder_mismatch: the vectors of ``core`` are of another encoder than this API serves
        503: the image engine cannot take the photo now (with ``Retry-After``)
        504: the frame engine missed its deadline for the image encoder
    """
    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Empty image file')
    return await core_search.search_by_image(session, image_bytes, top_k, min_score)


@router.post(
    '/text',
    response_model=SearchResponse,
    status_code=status.HTTP_200_OK,
    summary='Text-to-image search',
    description='Search for images using natural language queries. '
    'Encodes the text query with the core text encoder and searches the global index.',
    response_description='List of matching images with similarity scores',
)
async def search_by_text(
    session: DbSessionDep,
    text: str = Query(
        ...,
        min_length=1,
        max_length=500,
        description='Search query text (natural language)',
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
    use_cache: bool = Query(
        True,
        description='Use cached text embeddings for faster repeated queries',
    ),
) -> SearchResponse:
    """
    Search images using natural language text queries (CLIP text-to-image).

    Pipeline:
    1. Tokenize and encode query text via the core text encoder (OP_CORE_ENCODER)
    2. Nearest-neighbor search over the frame vectors of the core library
    3. Return top-k results above min_score threshold

    Use cases:
    - Semantic image search ("beach sunset", "red sports car")
    - Find images by content description
    - Zero-shot image retrieval

    Note: the score is the cosine between the text and the photo vectors, and text-to-image
    cosines are low (a good match is often 0.1 to 0.3, and the range depends on the encoder), so
    no fixed floor fits every encoder: the default 0 lets top_k decide. Raise min_score only
    after looking at the scores your encoder gives.

    Args:
        text: Search query in natural language (max 500 chars, truncated to 77 tokens)
        top_k: Maximum number of results to return (1-100)
        min_score: Minimum cosine similarity (0.0-1.0, default 0.0)
        use_cache: Use cached text embeddings for repeated queries

    Returns:
        SearchResponse with matching images ordered by relevance score.

    Raises:
        HTTPException 400: Empty or invalid query text
        409 encoder_mismatch: the vectors of ``core`` are of another encoder than this API serves
        504: the frame engine missed its deadline for the text encoder
    """
    if not text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail='Query text cannot be empty'
        )
    return await core_search.search_by_text(
        session, text.strip(), top_k, min_score, use_cache=use_cache
    )
