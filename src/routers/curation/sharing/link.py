"""What a link visitor reads: ``{V}`` is ``/curation/s``.

Open, password and guest name, the link's page, photos and pictures, and its zip (chapter 15 INTERFACE
sections 7 and 11). A visitor has no account: ``POST {V}/open`` and ``POST {V}/{link_id}/password`` are public
(their key, address and password travel in the body, never in a path or a query), every other route is of the
``link`` class and is served only to the cookie of its own link (``link_scope`` binds the owner's library under
the visitor's session, so the database itself refuses a link that was revoked a moment ago). A visitor answer is
``no-store``; a picture is ``private, max-age=600``.
"""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response

from src.config.curation import CURATION_PREFIX
from src.core.auth import request_context, set_link_cookie
from src.core.client_ip import client_address
from src.core.job_start_key import JobStartKey
from src.core.store_response import store_response
from src.domain.share_words import (
    LINK_PASSWORD_LOCK_WORDS,
    LINK_PASSWORD_WRONG_WORDS,
    link_cookie_name,
)
from src.domain.wire_ids import parse_dashed
from src.routers._read_only import VISITOR_SESSION_POST
from src.routers.curation._common_models import CacheKeyQ
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.routers.curation.sharing import _pictures, _videos
from src.routers.curation.sharing.scopes import LinkScopeDep, link_scope
from src.schemas.curation.config_common import JobRefWire, error_body
from src.schemas.curation.library_organise import MAX_PAGE
from src.schemas.curation.shared_video import SharedVideoPlayback
from src.schemas.curation.sharing import GuestName, LinkGate, LinkOpen, LinkPassword
from src.schemas.curation.sharing_reads import LinkView, SharedPhotoDetail, SharedPhotos, ShareZip
from src.services.accounts import rate_limits, sessions
from src.services.curation.list_cursor import CursorError
from src.services.rejections import rejection
from src.services.sharing import link_access, share_zip, views
from src.services.sharing.refusals import not_found


router = APIRouter(prefix='/s', tags=['Sharing: links'])
"""Public: open and password. The routes below ``{link_id}`` need the visitor's session of that link."""
visitor_router = APIRouter(prefix='/{link_id}', dependencies=[Depends(link_scope)])
PHOTO_PAGE_DEFAULT = 60


def _address(request: Request) -> str:
    return rate_limits.address_key(client_address(request))


def _base(link_id: str) -> str:
    return f'{CURATION_PREFIX}/s/{link_id}'


def _link_uuid(link_id: str) -> uuid.UUID:
    parsed = parse_dashed(link_id)
    if parsed is None:
        raise not_found('malformed_id')
    return parsed


def _visit(request: Request) -> link_access.LinkVisit:
    """The visitor's session ``authenticate`` read from the path's cookie (the guard has judged it)."""
    found: link_access.LinkVisit | None = getattr(request.state, 'link_session', None)
    assert found is not None  # a ``link`` route is never served without one
    return found


def _answer(response: Response, visit: link_access.Visit) -> LinkGate:
    """The gate for the page, with the cookie when the visit made a token."""
    _pictures.set_no_store(response)
    if visit.token is not None and visit.expires_at is not None:
        set_link_cookie(response, visit.link_id, visit.token, visit.expires_at, sessions.utc_now())
    return visit.gate


@router.post('/open', response_model=LinkGate, openapi_extra=VISITOR_SESSION_POST)
async def open_link(body: LinkOpen, request: Request, response: Response) -> LinkGate:
    """Open a link by its key (taken from the address fragment) or its custom address. One 404 for a link nobody
    made and for a revoked one; 410 for an expired one. The answer holds no key and sets the link's cookie."""
    visit = await link_access.open_link(
        body, address=_address(request), context=request_context(request)
    )
    return _answer(response, visit)


@router.post('/{link_id}/password', response_model=LinkGate)
async def post_link_password(
    link_id: str, body: LinkPassword, request: Request, response: Response
) -> LinkGate:
    """Give the link's password. 403 `share_password_wrong` for a wrong one, 429 `share_password_locked` after ten wrong ones from this
    address or a hundred an hour for the link; the right one opens the session under a new cookie."""
    try:
        visit = await link_access.accept_password(
            link_id,
            request.cookies.get(link_cookie_name(str(_link_uuid(link_id)))),
            body.password,
            address=_address(request),
            context=request_context(request),
        )
    except link_access.WrongPasswordError:
        raise rejection(403, 'share_password_wrong', LINK_PASSWORD_WRONG_WORDS) from None
    except link_access.LinkLockedError as locked:
        raise HTTPException(
            status_code=429,
            detail=error_body('share_password_locked', LINK_PASSWORD_LOCK_WORDS),
            headers={'Retry-After': str(locked.retry_after)},
        ) from None
    return _answer(response, visit)


@visitor_router.put('/me', response_model=LinkGate)
async def put_guest_name(body: GuestName, request: Request, response: Response) -> LinkGate:
    """Keep the name uploads of this visit are shown under."""
    _pictures.set_no_store(response)
    return await link_access.set_guest_name(_visit(request), body.name)


@visitor_router.get('', response_model=LinkView)
async def get_link(request: Request, response: Response, scope: LinkScopeDep) -> LinkView:
    """The page of the link: who shared it, what the details choice shows, what the visitor may do, until when."""
    _pictures.set_no_store(response)
    return await link_access.link_view(scope, _visit(request))


@visitor_router.get('/photos', response_model=SharedPhotos)
async def get_link_photos(
    link_id: str,
    response: Response,
    scope: LinkScopeDep,
    cursor: CursorQ = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = PHOTO_PAGE_DEFAULT,
) -> SharedPhotos:
    """A page of the link's photos in the link's order, every photo under the share rule at this request."""
    _pictures.set_no_store(response)
    try:
        return await views.photo_page(scope, cursor, limit, base=_base(link_id))
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@visitor_router.get('/photos/{image_id}', response_model=SharedPhotoDetail)
async def get_link_photo(
    link_id: str, image_id: str, response: Response, scope: LinkScopeDep
) -> SharedPhotoDetail:
    """One photo with the details the link's choice shows."""
    _pictures.set_no_store(response)
    return await views.photo_detail(scope, image_id, base=_base(link_id))


@visitor_router.get('/photos/{image_id}/thumbnail', response_class=Response)
async def get_link_thumbnail(
    image_id: str,
    scope: LinkScopeDep,
    size: Annotated[
        int, Query(ge=32, le=512, description='Longest edge, 256 or 512 served.')
    ] = 256,
    c: CacheKeyQ = None,
) -> Response:
    del c  # a cache key for the client: the picture is named by the photo
    return await _pictures.send_picture(scope, image_id, 'thumbnail', size=size)


@visitor_router.get('/photos/{image_id}/preview', response_class=Response)
async def get_link_preview(
    image_id: str,
    scope: LinkScopeDep,
    c: CacheKeyQ = None,
) -> Response:
    del c  # a cache key for the client: the picture is named by the photo
    return await _pictures.send_picture(scope, image_id, 'preview')


@visitor_router.get('/photos/{image_id}/full', response_class=Response)
async def get_link_full(
    image_id: str,
    scope: LinkScopeDep,
    c: CacheKeyQ = None,
) -> Response:
    del c  # a cache key for the client: the picture is named by the photo
    return await _pictures.send_picture(scope, image_id, 'full')


@visitor_router.get('/photos/{image_id}/download', response_class=Response)
async def get_link_download(image_id: str, scope: LinkScopeDep) -> Response:
    """The photo as a file, only when the link allows downloads."""
    return await _pictures.send_download(scope, image_id)


@visitor_router.get('/videos/{image_id}/playback', response_model=SharedVideoPlayback)
async def get_link_video_playback(
    link_id: str, image_id: str, response: Response, scope: LinkScopeDep
) -> SharedVideoPlayback:
    """How the link's viewer plays a video: the file (a burned copy while a face or plate is to be covered), or
    that it is being prepared and when to ask again, or why it could not be."""
    _pictures.set_no_store(response)
    return await _videos.send_playback(scope, image_id, base=_base(link_id))


@visitor_router.get('/videos/{image_id}/file', response_class=Response)
async def get_link_video_file(
    request: Request, image_id: str, scope: LinkScopeDep, copy: _videos.CopyQ
) -> Response:
    """The file a playback answer named, with byte ranges; 409 when it is not ready or no longer current."""
    return await _videos.send_file(request, scope, image_id, copy)


@visitor_router.get('/videos/{image_id}/download', response_class=Response)
async def get_link_video_download(request: Request, image_id: str, scope: LinkScopeDep) -> Response:
    """The video as a file, only when the link allows downloads."""
    return await _videos.send_download(request, scope, image_id)


@visitor_router.post('/zip', status_code=202, response_model=JobRefWire)
async def post_link_zip(
    link_id: str, response: Response, scope: LinkScopeDep, _job_key: JobStartKey = None
) -> JobRefWire:
    """Start the zip of the link's photos and videos (one at a time per link, five a day). 409
    `zip_redaction_pending` with `Retry-After` while a video's covered copy is being made."""
    _pictures.set_no_store(response)
    return await share_zip.start(scope, _link_uuid(link_id))


@visitor_router.get('/zip/{export_id}', response_model=ShareZip)
async def get_link_zip(
    link_id: str, export_id: str, response: Response, scope: LinkScopeDep
) -> ShareZip:
    """The state of a zip of this link; 404 for any other id."""
    _pictures.set_no_store(response)
    return await share_zip.read_zip(scope, _link_uuid(link_id), export_id)


@visitor_router.get('/zip/{export_id}/file', response_class=Response)
async def get_link_zip_file(link_id: str, export_id: str, scope: LinkScopeDep) -> Response:
    """The zip itself, only while every photo in it is still shared and within its 24 hours."""
    stored = await share_zip.zip_file(scope, _link_uuid(link_id), export_id)
    return store_response(stored)


router.include_router(visitor_router)
