"""What a signed-in recipient reads: ``{R}`` is ``/curation/shared``.

Albums shared with the person, their photos and pictures, the activity of an album, and the libraries
shared as a partner. Lanes L-AL, L-AC and L-CP append theirs; the partner routes (lane L-PA) are the
last section.
"""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request, Response

from src.config.curation_accessors import base_curation_config
from src.core.auth import current_principal
from src.routers.curation._api_error import api_error
from src.routers.curation.sharing._pictures import send_download, send_picture, set_no_store
from src.routers.curation.sharing.scopes import PartnerScopeDep, partner_scope
from src.schemas.curation.library_organise import PageQuery
from src.schemas.curation.sharing_reads import (
    PartnerLibrary,
    SharedPartners,
    SharedPhotoDetail,
    SharedPhotos,
)
from src.services.curation.list_cursor import CursorError
from src.services.sharing import partners, views
from src.services.sharing.refusals import not_found


router = APIRouter(prefix='/shared', tags=['Sharing: shared with me'])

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


def _base(partner_id: str) -> str:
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
        return await views.photo_page(scope, page.cursor, page.limit, base=_base(partner_id))
    except CursorError as exc:
        raise api_error(400, 'cursor_invalid', str(exc)) from exc


@partner_router.get('/photos/{image_id}', response_model=SharedPhotoDetail)
async def get_partner_photo(
    partner_id: str, image_id: str, scope: PartnerScopeDep, response: Response
) -> SharedPhotoDetail:
    """One photo with exactly the details the share's choice allows; no favourite, pick, note or person."""
    set_no_store(response)
    return await views.photo_detail(scope, image_id, base=_base(partner_id))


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
