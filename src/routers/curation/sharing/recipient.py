"""What a signed-in recipient reads: ``{R}`` is ``/curation/shared``.

Albums shared with the person, their photos and pictures, the activity of an album, and the libraries
shared as a partner. Lane L-AL holds the album routes; the activity routes are L-AC's, the partner routes
(lane L-PA) are the last section, and L-CP's copy route ends the file. Every album route takes the share through
``AlbumScopeDep`` (the guard finds it live, binds its library and enforces the route's least role from
``ROUTE_ROLES``), so no handler can forget either.
"""

from __future__ import annotations

import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request, Response

from src.config.curation_accessors import base_curation_config
from src.core.auth import Principal, PrincipalDep, current_principal, request_context
from src.core.job_start_key import JobStartKey
from src.domain.share_words import ACTIVITY_PAGE
from src.routers.curation._api_error import api_error, revision_conflict_error
from src.routers.curation._common_models import CacheKeyQ
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.routers.curation.sharing import _videos
from src.routers.curation.sharing._pictures import send_download, send_picture, set_no_store
from src.routers.curation.sharing.scopes import (
    AlbumScopeDep,
    PartnerScopeDep,
    album_scope,
    partner_scope,
)
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_organise import PageQuery
from src.schemas.curation.shared_video import SharedVideoPlayback
from src.schemas.curation.sharing_reads import (
    CommentCreate,
    LikeCreate,
    PartnerLibrary,
    ShareActivity,
    ShareActivityItem,
    SharedAlbum,
    SharedAlbumEdit,
    SharedCopy,
    SharedCopyStatus,
    SharedOrder,
    SharedPartners,
    SharedPhotoDetail,
    SharedPhotos,
    SharedRemove,
    SharedWithMe,
)
from src.services.curation.list_cursor import CursorError
from src.services.record.human import RevisionConflictError
from src.services.sharing import activity, albums, copy, partners, views
from src.services.sharing.refusals import not_found


PersonDep = Annotated[Principal, Depends(current_principal)]

router = APIRouter(prefix='/shared', tags=['Sharing: shared with me'])

# --- activity (lane L-AC): comments, likes and what happened in an album ---------------------------------------

activity_router = APIRouter(
    prefix='/albums/{share_id}/activity',
    tags=['Sharing: activity'],
    dependencies=[Depends(album_scope)],
)


def _person_ids(principal: Principal) -> tuple[int, uuid.UUID]:
    """The signed-in person's key and public id: a job's or a service's key is no recipient."""
    if principal.kind != 'user' or principal.user_key is None or principal.user_id is None:
        raise not_found('no_person')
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
    cursor: CursorQ = None,
) -> ShareActivity:
    """Newest first, one keyset page. A line about a photo that is not shared now is left out."""
    person, _ = _person_ids(principal)
    try:
        return await activity.activity_page(
            scope, person=person, after=cursor, limit=ACTIVITY_PAGE, base=_album_base(share_id)
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@activity_router.post(
    '',
    status_code=201,
    response_model=ShareActivityItem,
    summary='Comment on an album or a photo, or like a photo',
    responses={
        200: {
            'model': ShareActivityItem,
            'description': 'The photo was already liked by you: the existing like.',
        }
    },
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
    person, person_id = _person_ids(principal)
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
    person, _ = _person_ids(principal)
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
    """The library's shared photos newest first by the time they were taken, undated last, a page at a time."""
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
    """One photo with exactly the details the share's choice allows; no favorite, pick, note or person."""
    set_no_store(response)
    return await views.photo_detail(scope, image_id, base=_partner_base(partner_id))


@partner_router.get('/photos/{image_id}/thumbnail', response_class=Response)
async def get_partner_thumbnail(
    image_id: str,
    scope: PartnerScopeDep,
    size: Literal[256, 512] = 256,
    c: CacheKeyQ = None,
) -> Response:
    """The photo at 256 or 512 pixels on its long side, without details."""
    del c  # a cache key for the client: the picture is named by the photo
    return await send_picture(scope, image_id, 'thumbnail', size=size)


@partner_router.get('/photos/{image_id}/preview', response_class=Response)
async def get_partner_preview(
    image_id: str,
    scope: PartnerScopeDep,
    c: CacheKeyQ = None,
) -> Response:
    """The photo at 1600 pixels on its long side, without details."""
    del c  # a cache key for the client: the picture is named by the photo
    return await send_picture(scope, image_id, 'preview')


@partner_router.get('/photos/{image_id}/full', response_class=Response)
async def get_partner_full(
    image_id: str,
    scope: PartnerScopeDep,
    c: CacheKeyQ = None,
) -> Response:
    """The whole frame up to 8192 pixels, without details."""
    del c  # a cache key for the client: the picture is named by the photo
    return await send_picture(scope, image_id, 'full')


@partner_router.get('/photos/{image_id}/download', response_class=Response)
async def download_partner_photo(image_id: str, scope: PartnerScopeDep) -> Response:
    """The photo as a file, only when the share allows downloads (404 otherwise)."""
    return await send_download(scope, image_id)


@partner_router.get('/videos/{image_id}/playback', response_model=SharedVideoPlayback)
async def get_partner_video_playback(
    partner_id: str, image_id: str, scope: PartnerScopeDep, response: Response
) -> SharedVideoPlayback:
    """How to play a video of the library: its file (a burned copy while a face or plate is to be covered), or
    that it is being prepared and when to ask again, or why it could not be."""
    set_no_store(response)
    return await _videos.send_playback(scope, image_id, base=_partner_base(partner_id))


@partner_router.get('/videos/{image_id}/file', response_class=Response)
async def get_partner_video_file(
    request: Request, image_id: str, scope: PartnerScopeDep, copy: _videos.CopyQ
) -> Response:
    """The file a playback answer named, with byte ranges; 409 when it is not ready or no longer current."""
    return await _videos.send_file(request, scope, image_id, copy)


@partner_router.get('/videos/{image_id}/download', response_class=Response)
async def download_partner_video(
    request: Request, image_id: str, scope: PartnerScopeDep
) -> Response:
    """The video as a file, only when the share allows downloads (404 otherwise)."""
    return await _videos.send_download(request, scope, image_id)


router.include_router(partner_router)


def _person(principal: PrincipalDep) -> int:
    """The key of the signed-in person: a job's or a service's key is no recipient."""
    if principal.kind != 'user' or principal.user_key is None:
        raise not_found('no_person')
    return principal.user_key


@router.get('', response_model=SharedWithMe)
async def get_shared_with_me(principal: PrincipalDep, response: Response) -> SharedWithMe:
    """The albums shared with you, directly or through a group you are in, newest share first. Each carries
    your role, what you may do as served flags, and a count and cover under the share's own rule."""
    set_no_store(response)
    return await albums.shared_with_me(_person(principal))


@router.get('/albums/{share_id}', response_model=SharedAlbum)
async def get_shared_album(scope: AlbumScopeDep, share_id: str, response: Response) -> SharedAlbum:
    """One album shared with you: title, owner, cover, count, your role and every permission as a flag."""
    set_no_store(response)
    return await views.shared_album(scope, share_id, base=albums.album_base(share_id))


@router.get('/albums/{share_id}/photos', response_model=SharedPhotos)
async def get_shared_photos(
    scope: AlbumScopeDep,
    share_id: str,
    page: Annotated[PageQuery, Query()],
    response: Response,
) -> SharedPhotos:
    """A page of the album's photos in the album's own order. Every photo passes the share rule now, so one
    hidden, archived or trashed a moment ago is not on the next page."""
    set_no_store(response)
    return await views.photo_page(scope, page.cursor, page.limit, base=albums.album_base(share_id))


@router.get('/albums/{share_id}/photos/{image_id}', response_model=SharedPhotoDetail)
async def get_shared_photo(
    scope: AlbumScopeDep, share_id: str, image_id: str, response: Response
) -> SharedPhotoDetail:
    """One photo with exactly the details the share's choice allows."""
    set_no_store(response)
    return await views.photo_detail(scope, image_id, base=albums.album_base(share_id))


@router.get('/albums/{share_id}/photos/{image_id}/thumbnail')
async def get_shared_thumbnail(
    scope: AlbumScopeDep,
    image_id: str,
    size: Literal[256, 512] = 256,
    c: CacheKeyQ = None,
) -> Response:
    """A thumbnail, 256 or 512 pixels on the long side."""
    del c  # a cache key for the client: the picture is named by the photo
    return await send_picture(scope, image_id, 'thumbnail', size=size)


@router.get('/albums/{share_id}/photos/{image_id}/preview')
async def get_shared_preview(
    scope: AlbumScopeDep,
    image_id: str,
    c: CacheKeyQ = None,
) -> Response:
    """The 1600 pixel preview."""
    del c  # a cache key for the client: the picture is named by the photo
    return await send_picture(scope, image_id, 'preview')


@router.get('/albums/{share_id}/photos/{image_id}/full')
async def get_shared_full(
    scope: AlbumScopeDep,
    image_id: str,
    c: CacheKeyQ = None,
) -> Response:
    """The whole frame, up to 8192 pixels on the long side."""
    del c  # a cache key for the client: the picture is named by the photo
    return await send_picture(scope, image_id, 'full')


@router.get('/albums/{share_id}/photos/{image_id}/download')
async def get_shared_download(scope: AlbumScopeDep, image_id: str) -> Response:
    """The photo as a file, only when the album allows downloads (else the one 404)."""
    return await send_download(scope, image_id)


@router.get('/albums/{share_id}/videos/{image_id}/playback', response_model=SharedVideoPlayback)
async def get_shared_video_playback(
    scope: AlbumScopeDep, share_id: str, image_id: str, response: Response
) -> SharedVideoPlayback:
    """How to play a video of the album: its file (a burned copy while a face or plate is to be covered), or that
    it is being prepared and when to ask again, or why it could not be."""
    set_no_store(response)
    return await _videos.send_playback(scope, image_id, base=albums.album_base(share_id))


@router.get('/albums/{share_id}/videos/{image_id}/file', response_class=Response)
async def get_shared_video_file(
    request: Request, scope: AlbumScopeDep, image_id: str, copy: _videos.CopyQ
) -> Response:
    """The file a playback answer named, with byte ranges; 409 when it is not ready or no longer current."""
    return await _videos.send_file(request, scope, image_id, copy)


@router.get('/albums/{share_id}/videos/{image_id}/download', response_class=Response)
async def get_shared_video_download(
    request: Request, scope: AlbumScopeDep, image_id: str
) -> Response:
    """The video as a file, only when the album allows downloads (else the one 404)."""
    return await _videos.send_download(request, scope, image_id)


@router.patch('/albums/{share_id}', response_model=SharedAlbum)
async def patch_shared_album(
    scope: AlbumScopeDep, share_id: str, body: SharedAlbumEdit, response: Response
) -> SharedAlbum:
    """An editor changes the title, the description or the cover. 409 `revision_conflict` when the album
    changed since it was loaded."""
    set_no_store(response)
    try:
        return await albums.edit_album(scope, share_id, body)
    except RevisionConflictError as exc:
        raise revision_conflict_error('this album', exc.actual) from exc


@router.put('/albums/{share_id}/order', response_model=SharedAlbum)
async def put_shared_order(
    scope: AlbumScopeDep, share_id: str, body: SharedOrder, response: Response
) -> SharedAlbum:
    """An editor moves photos to just after another (null: to the front). The owner can undo it."""
    set_no_store(response)
    try:
        return await albums.reorder_album(scope, share_id, body)
    except RevisionConflictError as exc:
        raise revision_conflict_error('this album', exc.actual) from exc


@router.delete('/albums/{share_id}/photos', response_model=SharedAlbum)
async def delete_shared_photos(
    scope: AlbumScopeDep,
    share_id: str,
    body: SharedRemove,
    principal: PrincipalDep,
    response: Response,
) -> SharedAlbum:
    """Take photos out of the album, never into the trash. A contributor may take out the photos they added,
    an editor any photo the album shows."""
    set_no_store(response)
    return await albums.remove_photos(scope, share_id, _person(principal), body)


@router.delete('/albums/{share_id}/membership', status_code=204)
async def delete_shared_membership(
    scope: AlbumScopeDep, share_id: str, principal: PrincipalDep, request: Request
) -> Response:
    """Leave the album: a direct share ends, a share through a group ends for you while you stay in the group."""
    await albums.leave(scope, share_id, _person(principal), request_context(request))
    return Response(status_code=204)


@router.post('/albums/{share_id}/copy', status_code=202, response_model=JobRefWire)
async def post_shared_copy(
    scope: AlbumScopeDep,
    share_id: str,
    body: SharedCopy,
    principal: PrincipalDep,
    response: Response,
    _job_key: JobStartKey = None,
) -> JobRefWire:
    """Copy photos of your own library into the album (a contributor or an editor). The job reads each photo under
    your library's own rules, never copies one the album's library already holds, and answers how many photos were
    added and how many were not. 404 for a library that is not yours, 409 `location_forbidden` when your library's
    location policy keeps no place, 409 `job_busy` while another copy into this album runs."""
    set_no_store(response)
    return await copy.start(scope, share_id, _person(principal), body)


@router.get('/albums/{share_id}/copy/{job_id}', response_model=SharedCopyStatus)
async def get_shared_copy(
    scope: AlbumScopeDep,
    share_id: str,
    job_id: uuid.UUID,
    principal: PrincipalDep,
    response: Response,
) -> SharedCopyStatus:
    """One copy you started: its state and progress, and when it ends how many photos were added, not added and
    left out by your own library's rules, with the sentence to show. 404 for anyone else, another album's job or
    an unknown id."""
    set_no_store(response)
    return await copy.status(scope, share_id, _person(principal), job_id)
