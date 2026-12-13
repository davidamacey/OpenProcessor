"""Curation router sub-module: the compare view of two to four photos (``{L}`` is ``/library``).

``GET {L}/compare`` answers each photo's picture pyramid, where to look and measured facts, in the order asked. A thin
adapter over :mod:`src.services.library.compare`; the route needs a library project (409 ``project_not_library``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.db.session import project_tx
from src.routers.curation._common import router
from src.schemas.curation.library_compare import CompareResponse
from src.services.library import compare
from src.services.library.scope import require_library


@router.get(
    '/library/compare',
    response_model=CompareResponse,
    tags=['Library'],
    dependencies=[Depends(require_library)],
)
async def get_compare(
    session: DbSessionDep,
    image_ids: Annotated[
        list[str],
        Query(
            min_length=compare.MIN_PHOTOS,
            max_length=compare.MAX_PHOTOS,
            description='The photos to compare, two to four, repeated: `image_ids=a&image_ids=b`.',
        ),
    ],
) -> CompareResponse:
    """What a compare view of two to four photos needs: for each one its picture pyramid, where to look (no face
    while faces are off or covered), its measured facts in words and the boxes the in-app privacy action covers.
    422 outside two to four different photos or for a video, 404 for an id this library does not hold."""
    project = current_project_id()
    async with project_tx(session, project):
        return await compare.read_compare(session, project, image_ids)
