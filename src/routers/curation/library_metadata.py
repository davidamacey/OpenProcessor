"""Curation router sub-module: the library's metadata (``{L}`` is ``/library`` of a project).

``GET {L}/media/{media_id}/metadata`` serves what the file says beside what is served and what a
person changed; ``{L}/keywords`` is the keyword tree a person edits. Every route needs a library
project (``409 project_not_library``).
"""

from typing import Annotated

from fastapi import Depends, HTTPException, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.schemas.curation.library_metadata import (
    Keyword,
    KeywordCreate,
    KeywordPatch,
    KeywordTree,
    MediaMetadata,
)
from src.schemas.curation.library_organise import DEFAULT_PAGE, MAX_PAGE
from src.services.curation.list_cursor import CursorError
from src.services.library.metadata import keywords, view
from src.services.library.scope import require_library
from src.services.record.human import KeywordExistsError


TAG = 'Library metadata'
LIBRARY = [Depends(require_library)]


@router.get(
    '/library/media/{media_id}/metadata',
    response_model=MediaMetadata,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_media_metadata(media_id: str, session: DbSessionDep) -> MediaMetadata:
    """The photo's file values, served values, the corrections over them, title, caption and
    keywords. 404 for a photo of another project or one that is gone."""
    found = await view.read_media_metadata(session, current_project_id(), media_id)
    if found is None:
        raise api_error(404, 'not_found', f'no media {media_id} in this library')
    return found


def _exists() -> HTTPException:
    return api_error(409, 'keyword_exists', 'a keyword of that name exists under that parent')


@router.get('/library/keywords', response_model=KeywordTree, tags=[TAG], dependencies=LIBRARY)
async def list_keywords(
    session: DbSessionDep,
    cursor: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = DEFAULT_PAGE,
) -> KeywordTree:
    """The keyword tree, a page at a time in (parent, name) order, each keyword with the photos
    under it (its subtree included)."""
    try:
        page, next_cursor, total, capped = await keywords.keyword_page(
            session, current_project_id(), cursor, limit
        )
    except CursorError as exc:
        raise api_error(400, 'cursor_invalid', str(exc)) from exc
    return KeywordTree(
        keywords=page,
        next_cursor=next_cursor,
        total=total,
        total_capped=capped,
        total_unknown=False,
    )


@router.post('/library/keywords', response_model=Keyword, tags=[TAG], dependencies=LIBRARY)
async def create_keyword(body: KeywordCreate) -> Keyword:
    """A keyword under a parent (409 `keyword_exists` for a name taken under it)."""
    try:
        return await keywords.create_keyword(current_project_id(), body.name, body.parent_id)
    except KeywordExistsError as exc:
        raise _exists() from exc


@router.patch(
    '/library/keywords/{keyword_id}', response_model=Keyword, tags=[TAG], dependencies=LIBRARY
)
async def patch_keyword(keyword_id: str, body: KeywordPatch) -> Keyword:
    """Rename and/or move a keyword (409 `keyword_exists`); its photos keep it."""
    try:
        return await keywords.patch_keyword(
            current_project_id(),
            keyword_id,
            name=body.name,
            parent_id=body.parent_id,
            move='parent_id' in body.model_fields_set,
        )
    except KeywordExistsError as exc:
        raise _exists() from exc


@router.delete(
    '/library/keywords/{keyword_id}', response_model=Keyword, tags=[TAG], dependencies=LIBRARY
)
async def delete_keyword(keyword_id: str) -> Keyword:
    """Remove a keyword from every photo and answer it as it was (409 `keyword_has_children`
    while it has children)."""
    return await keywords.delete_keyword(current_project_id(), keyword_id)
