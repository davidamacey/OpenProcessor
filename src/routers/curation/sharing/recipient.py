"""What a signed-in recipient reads: ``{R}`` is ``/curation/shared``.

Albums shared with the person, their photos and pictures, the activity of an album, and the libraries
shared as a partner. Lane L-AL holds the album routes; lanes L-AC, L-PA and L-CP append theirs. Every album
route takes the share through ``AlbumScopeDep`` (the guard finds it live, binds its library and enforces the
route's least role from ``ROUTE_ROLES``), so no handler can forget either.
"""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request, Response

from src.core.auth import PrincipalDep, request_context
from src.routers.curation._api_error import revision_conflict_error
from src.routers.curation.sharing._pictures import send_download, send_picture, set_no_store
from src.routers.curation.sharing.scopes import AlbumScopeDep
from src.schemas.curation.library_organise import PageQuery
from src.schemas.curation.sharing_reads import (
    SharedAlbum,
    SharedAlbumEdit,
    SharedOrder,
    SharedPhotoDetail,
    SharedPhotos,
    SharedRemove,
    SharedWithMe,
)
from src.services.record.human import RevisionConflictError
from src.services.sharing import albums, views
from src.services.sharing.refusals import not_found


router = APIRouter(prefix='/shared', tags=['Sharing: shared with me'])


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
    scope: AlbumScopeDep, image_id: str, size: Literal[256, 512] = 256
) -> Response:
    """A thumbnail, 256 or 512 pixels on the long side."""
    return await send_picture(scope, image_id, 'thumbnail', size=size)


@router.get('/albums/{share_id}/photos/{image_id}/preview')
async def get_shared_preview(scope: AlbumScopeDep, image_id: str) -> Response:
    """The 1600 pixel preview."""
    return await send_picture(scope, image_id, 'preview')


@router.get('/albums/{share_id}/photos/{image_id}/full')
async def get_shared_full(scope: AlbumScopeDep, image_id: str) -> Response:
    """The whole frame, up to 8192 pixels on the long side."""
    return await send_picture(scope, image_id, 'full')


@router.get('/albums/{share_id}/photos/{image_id}/download')
async def get_shared_download(scope: AlbumScopeDep, image_id: str) -> Response:
    """The photo as a file, only when the album allows downloads (else the one 404)."""
    return await send_download(scope, image_id)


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
