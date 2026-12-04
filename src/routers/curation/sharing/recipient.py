"""What a signed-in recipient reads: ``{R}`` is ``/curation/shared``.

Albums shared with the person, their photos and pictures, the activity of an album, and the libraries
shared as a partner. Lanes L-AL, L-PA and L-CP append theirs; the activity routes are L-AC's.
"""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response

from src.config.curation_accessors import base_curation_config
from src.core.auth import Principal, current_principal
from src.domain.share_words import ACTIVITY_PAGE, SHARE_NOT_FOUND_WORDS
from src.routers.curation._api_error import api_error
from src.routers.curation._cursor_params import cursor_refused
from src.routers.curation.sharing.scopes import AlbumScopeDep, album_scope
from src.schemas.curation.sharing_reads import (
    CommentCreate,
    LikeCreate,
    ShareActivity,
    ShareActivityItem,
)
from src.services.curation.list_cursor import CursorError
from src.services.sharing import activity


PersonDep = Annotated[Principal, Depends(current_principal)]

router = APIRouter(prefix='/shared', tags=['Sharing: shared with me'])

# --- activity (lane L-AC): comments, likes and what happened in an album ---------------------------------------

activity_router = APIRouter(
    prefix='/albums/{share_id}/activity',
    tags=['Sharing: activity'],
    dependencies=[Depends(album_scope)],
)


def _person(principal: Principal) -> tuple[int, uuid.UUID]:
    """The signed-in person (the scope dependency already refused a request with none)."""
    if principal.user_key is None or principal.user_id is None:
        raise api_error(404, 'share_not_found', SHARE_NOT_FOUND_WORDS)
    return principal.user_key, principal.user_id


def _base(share_id: str) -> str:
    return f'{base_curation_config().api_prefix}/shared/albums/{share_id}'


@activity_router.get(
    '', response_model=ShareActivity, summary='The comments, likes and added photos of an album'
)
async def get_activity(
    share_id: str,
    scope: AlbumScopeDep,
    principal: PersonDep,
    after: Annotated[
        str | None, Query(description='The `next_after` of the previous page.')
    ] = None,
) -> ShareActivity:
    """Newest first, one keyset page. A line about a photo that is not shared now is left out."""
    person, _ = _person(principal)
    try:
        return await activity.activity_page(
            scope, person=person, after=after, limit=ACTIVITY_PAGE, base=_base(share_id)
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@activity_router.post(
    '',
    status_code=201,
    response_model=ShareActivityItem,
    summary='Comment on an album or a photo, or like a photo',
    responses={200: {'description': 'The photo was already liked by you: the existing like.'}},
)
async def post_activity(
    share_id: str,
    body: CommentCreate | LikeCreate,
    scope: AlbumScopeDep,
    principal: PersonDep,
    response: Response,
) -> ShareActivityItem:
    """A comment (`body`, and `image_id` for one photo) or a like (`image_id`). 403 `share_comment_refused`
    while comments are off, 422 for text that is not allowed; a photo that is not shared now is the one 404."""
    person, person_id = _person(principal)
    if isinstance(body, CommentCreate):
        return await activity.post_comment(
            scope,
            person=person,
            person_id=person_id,
            share_id=share_id,
            body=body.body,
            image_id=body.image_id,
            base=_base(share_id),
        )
    item, created = await activity.post_like(
        scope, person=person, image_id=body.image_id, base=_base(share_id)
    )
    if not created:
        response.status_code = 200
    return item


@activity_router.delete('/{activity_id}', status_code=204, summary='Delete a comment or a like')
async def delete_activity(activity_id: str, scope: AlbumScopeDep, principal: PersonDep) -> Response:
    """The author's own line, or any line when you own the library. Anyone else gets the one 404."""
    person, _ = _person(principal)
    await activity.delete_activity(scope, person=person, activity_id=activity_id)
    return Response(status_code=204)


router.include_router(activity_router)
