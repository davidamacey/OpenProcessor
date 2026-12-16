"""Curation router sub-module: the library search.

``GET {L}/search`` finds photos by the words typed (title, caption, keywords, text in the picture; a
quoted phrase matches in sequence), by meaning and by a photo as the example, together with the
library filter; ``GET {L}/search/suggest`` says what a typed prefix could mean; ``GET {L}/colours``
serves the colors of the ``colour`` filter and ``GET {L}/colours/{color}/photos`` the photos that show one
color, strongest first. Every route needs a
library project (409 ``project_not_library``). The text is encoded before the database session is
used (the session holds no connection until its first statement).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Query, Request

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.db.session import project_tx
from src.domain.colours import index_of
from src.routers.curation._common import router
from src.routers.curation._search_params import (
    ready_text_tower,
    require_search_enabled,
    search_executor,
)
from src.schemas.curation.library_search import (
    ColourChoices,
    ColourPhotos,
    ColourPhotosQuery,
    LibrarySearch,
    SearchQuery,
    SearchSuggest,
    SuggestQuery,
)
from src.services.library import colours, search
from src.services.library.scope import require_library


_LIBRARY = [Depends(require_library)]


def _bad_request(exc: ValueError) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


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
    library filter; a photo below the search floor of the library's image model is left out. A typed
    class name also ranks the videos it is seen in and opens each at its best track. With a
    `class_name` filter and neither `q` nor an example, the photos and videos of the class,
    strongest detection first; with any other filter alone, the timeline's list."""
    await require_search_enabled()
    try:
        return await search.search_library(
            session,
            current_project_id(),
            q,
            search.TextEncoder(
                lambda space: ready_text_tower(request, 'the library search', space),
                search_executor(),
            ),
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


@router.get(
    '/library/colours',
    response_model=ColourChoices,
    tags=['Library search'],
    dependencies=_LIBRARY,
)
async def get_library_colours(session: DbSessionDep) -> ColourChoices:
    """The colors photos can be searched by (`colour` filter term) and how many photos have none
    read yet: the engine counts them at ingest, so older photos get them by ingesting again."""
    project = current_project_id()
    async with project_tx(session, project):
        return await colours.colour_choices(session, project)


@router.get(
    '/library/colours/{colour}/photos',
    response_model=ColourPhotos,
    tags=['Library search'],
    dependencies=_LIBRARY,
    responses={
        422: {'description': 'The color is not one `GET {L}/colours` serves; `detail` lists them.'}
    },
)
async def get_colour_photos(
    colour: str, session: DbSessionDep, q: Annotated[ColourPhotosQuery, Query()]
) -> ColourPhotos:
    """The photos that clearly show `colour`, strongest first, inside the other filter terms: what a
    person sees when they pick a color. Photos ingested before colors were read are in no color."""
    try:
        index_of(colour)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        return await colours.ranked_photos(session, current_project_id(), colour, q)
    except ValueError as exc:
        raise _bad_request(exc) from exc
