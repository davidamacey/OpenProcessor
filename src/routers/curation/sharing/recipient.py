"""What a signed-in recipient reads: ``{R}`` is ``/curation/shared``.

Albums shared with the person, their photos and pictures, the activity of an album, and the libraries
shared as a partner. Lanes L-AL and L-CP append theirs; the activity routes are L-AC's and the partner
routes (lane L-PA) are the last section.
"""

from __future__ import annotations

import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request, Response

from src.config.curation_accessors import base_curation_config
from src.core.auth import Principal, current_principal
from src.domain.share_words import ACTIVITY_PAGE, SHARE_NOT_FOUND_WORDS
from src.routers.curation._api_error import api_error
from src.routers.curation._cursor_params import cursor_refused
from src.routers.curation.sharing._pictures import send_download, send_picture, set_no_store
from src.routers.curation.sharing.scopes import (
    AlbumScopeDep,
    PartnerScopeDep,
    album_scope,
    partner_scope,
)
from src.schemas.curation.library_organise import PageQuery
from src.schemas.curation.sharing_reads import (
    CommentCreate,
    LikeCreate,
    PartnerLibrary,
    ShareActivity,
    ShareActivityItem,
    SharedPartners,
    SharedPhotoDetail,
    SharedPhotos,
)
from src.services.curation.list_cursor import CursorError
from src.services.sharing import activity, partners, views
from src.services.sharing.refusals import not_found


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


def _album_base(share_id: str) -> str:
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
            scope, person=person, after=after, limit=ACTIVITY_PAGE, base=_album_base(share_id)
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
            base=_album_base(share_id),
        )
    item, created = await activity.post_like(
        scope, person=person, image_id=body.image_id, base=_album_base(share_id)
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


# --- libraries shared as a partner (lane L-PA) ---------------------------------------------------------


@router.get('/partners', response_model=SharedPartners)
async def list_partner_libraries(request: Request, response: Response) -> SharedPartners:
    """The libraries shared whole with the signed-in person, each with its owner, its shared photo count
    and its months. A share that is not live is not listed."""
    principal = current_principal(request)
    if principal.kind != 'user' or principal.user_key is None:
        raise not_found('no_person')
    set_no_store(response)
    return await partners.libraries_shared_with(principal.user_key)


partner_router = APIRouter(
    prefix='/partners/{partner_id}',
    tags=['Sharing: shared with me'],
    dependencies=[Depends(partner_scope)],
)


def _partner_base(partner_id: str) -> str:
    return partners.partner_base(base_curation_config().api_prefix, partner_id)


@partner_router.get('', response_model=PartnerLibrary)
async def get_partner_library(
    partner_id: str, scope: PartnerScopeDep, response: Response
) -> PartnerLibrary:
    """One library shared with me: title, the owner's name, how many photos it shows and how many per month."""
    set_no_store(response)
    return await partners.library_of(scope, partner_id)


@partner_router.get('/photos', response_model=SharedPhotos)
async def list_partner_photos(
    partner_id: str,
    scope: PartnerScopeDep,
    page: Annotated[PageQuery, Query()],
    response: Response,
) -> SharedPhotos:
    """The library's shared photos in the order they were taken (dated, then undated), a page at a time."""
    set_no_store(response)
    try:
        return await views.photo_page(
            scope, page.cursor, page.limit, base=_partner_base(partner_id)
        )
    except CursorError as exc:
        raise api_error(400, 'cursor_invalid', str(exc)) from exc


@partner_router.get('/photos/{image_id}', response_model=SharedPhotoDetail)
async def get_partner_photo(
    partner_id: str, image_id: str, scope: PartnerScopeDep, response: Response
) -> SharedPhotoDetail:
    """One photo with exactly the details the share's choice allows; no favourite, pick, note or person."""
    set_no_store(response)
    return await views.photo_detail(scope, image_id, base=_partner_base(partner_id))


@partner_router.get('/photos/{image_id}/thumbnail', response_class=Response)
async def get_partner_thumbnail(
    image_id: str, scope: PartnerScopeDep, size: Literal[256, 512] = 256
) -> Response:
    """The photo at 256 or 512 pixels on its long side, without details."""
    return await send_picture(scope, image_id, 'thumbnail', size=size)


@partner_router.get('/photos/{image_id}/preview', response_class=Response)
async def get_partner_preview(image_id: str, scope: PartnerScopeDep) -> Response:
    """The photo at 1600 pixels on its long side, without details."""
    return await send_picture(scope, image_id, 'preview')


@partner_router.get('/photos/{image_id}/full', response_class=Response)
async def get_partner_full(image_id: str, scope: PartnerScopeDep) -> Response:
    """The whole frame up to 8192 pixels, without details."""
    return await send_picture(scope, image_id, 'full')


@partner_router.get('/photos/{image_id}/download', response_class=Response)
async def download_partner_photo(image_id: str, scope: PartnerScopeDep) -> Response:
    """The photo as a file, only when the share allows downloads (404 otherwise)."""
    return await send_download(scope, image_id)


router.include_router(partner_router)
