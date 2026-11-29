"""Curation router sub-module: understanding what a person types (the understood sentence, the
question, the look-up).

``GET {L}/search/understand`` splits a typed sentence into chips and leftover words by rules and
database reads only (no model, no job); chapter 10's other lanes append ``POST {L}/search/ask`` and its
read, ``POST {L}/photos/{image_id}/lookup`` and its read. Each is a thin adapter over one service
function; the paths are literal beside ``{L}/search``, so each resolves to its own handler.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.schemas.curation.library_understand import UnderstandQuery, Understood
from src.services.library import understand
from src.services.library.scope import require_library


_LIBRARY = [Depends(require_library)]


@router.get(
    '/library/search/understand',
    response_model=Understood,
    tags=['Library search'],
    dependencies=_LIBRARY,
)
async def get_library_understand(
    session: DbSessionDep, q: Annotated[UnderstandQuery, Query()]
) -> Understood:
    """A typed sentence as the chips it names (people, places, dates, cameras, albums, keywords,
    objects, meanings) and the words left for the search; `drop` removes chips (their words return),
    `pick` chooses an alternative. The photos are `GET .../library/search` with the served filter and
    words."""
    return await understand.understand(session, current_project_id(), q)


__all__ = ['router']
