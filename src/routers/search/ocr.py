"""POST /search/ocr: search images by OCR text content."""

from fastapi import HTTPException, Query, status

from src.core.db_session import DbSessionDep
from src.routers.search._router import router
from src.schemas.search import OCRSearchResponse
from src.services import core_search


@router.post(
    '/ocr',
    response_model=OCRSearchResponse,
    status_code=status.HTTP_200_OK,
    summary='Search images by text content',
    description='Find images containing specific text using the text read from the photos. '
    'Ranked by the PostgreSQL text-search rank (ts_rank).',
    response_description='List of images containing matching text',
)
async def search_by_ocr(
    session: DbSessionDep,
    text: str = Query(
        ...,
        min_length=1,
        max_length=500,
        description='Text to search for in images',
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
        description='Minimum text relevance score (ts_rank, unbounded)',
    ),
    page: int = Query(0, ge=0, description='Page number (0-indexed); each page holds top_k images'),
    fuzzy: bool = Query(
        True,
        description='Match on any word of the query (prefix/substring); false matches the '
        'whole recognized line verbatim',
    ),
) -> OCRSearchResponse:
    """
    Search for images containing specific text read by OCR.

    Pipeline:
    1. Match the words against the search copy of each photo (PostgreSQL full-text search)
    2. Rank by ts_rank and read each photo's best-matching line
    3. Return images with matching text ordered by relevance

    Use cases:
    - Find screenshots with specific error messages
    - Search for images with signs, labels, or documents
    - Locate photos with visible text

    The search supports:
    - Exact phrase matching
    - Word-prefix matching
    - Case-insensitive search

    Args:
        text: Text to search for in images (supports partial matching)
        top_k: Results per page (1-100)
        min_score: Minimum text relevance score (ts_rank, unbounded)
        page: Page number (0-indexed)
        fuzzy: Match on any word of the query; false matches the whole line verbatim

    Returns:
        OCRSearchResponse with one result per matching image on the page (its best-matching
        text line) and ``total_results``, the number of matching images across all pages.

    Raises:
        HTTPException 400: Empty query text
        HTTPException 400: A page deeper than 10,000 photos
    """
    if not text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail='Query text cannot be empty'
        )
    return await core_search.search_by_ocr(
        session, text.strip(), top_k, min_score, page, fuzzy=fuzzy
    )
