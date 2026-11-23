"""Curation router sub-module: the library search.

``GET {L}/search`` finds photos by the words typed (title, caption, keywords, text in the picture; a
quoted phrase matches in sequence), by meaning and by a photo as the example, together with the
library filter; ``GET {L}/search/suggest`` says what a typed prefix could mean. Every route needs a
library project (409 ``project_not_library``). The text is encoded before the database session is
used (the session holds no connection until its first statement).
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import Depends, HTTPException, Query, Request

from src.config.project_context import current_project_id
from src.config.settings import TritonModelConfig
from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.routers.curation._search_params import require_search_enabled
from src.schemas.curation.library_organise import (
    LibrarySearch,
    SearchQuery,
    SearchSuggest,
    SuggestQuery,
)
from src.services.library import search
from src.services.library.scope import require_library


_LIBRARY = [Depends(require_library)]


def _bad_request(exc: ValueError) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


def _text_encoder(request: Request) -> Any:
    encoder = getattr(request.app.state, 'pe_encoder', None)
    if encoder is None or not encoder.ensure_text_ready():
        model = TritonModelConfig.PE_TEXT_MODEL if encoder is None else encoder.text_model
        raise HTTPException(
            status_code=503,
            detail=(
                f"the library search needs Triton's text model '{model}' and it is not ready: "
                'install it with ./openprocessor models install and check GET /health/pe_text'
            ),
        )
    return encoder


def _executor() -> Any:
    from src.app.resources import get_shared_executor  # looked up at call time: tests replace it

    try:
        return get_shared_executor()
    except RuntimeError:
        return None


@router.get(
    '/library/search',
    response_model=LibrarySearch,
    tags=['Library search'],
    dependencies=_LIBRARY,
)
async def get_library_search(
    request: Request, session: DbSessionDep, q: Annotated[SearchQuery, Query()]
) -> LibrarySearch:
    """Photos ranked by the words and the meaning of `q` (or like `example_image_id`) inside the
    library filter; a photo below the search floor of the library's image model is left out."""
    require_search_enabled()
    try:
        return await search.search_library(
            session,
            current_project_id(),
            q,
            search.TextEncoder(lambda: _text_encoder(request), _executor()),
        )
    except ValueError as exc:
        raise _bad_request(exc) from exc


@router.get(
    '/library/search/suggest',
    response_model=SearchSuggest,
    tags=['Library search'],
    dependencies=_LIBRARY,
)
async def get_search_suggest(
    session: DbSessionDep, q: Annotated[SuggestQuery, Query()]
) -> SearchSuggest:
    """Places, keywords, albums, classes and the words themselves that start with the typed text."""
    return await search.suggest(session, current_project_id(), q)
