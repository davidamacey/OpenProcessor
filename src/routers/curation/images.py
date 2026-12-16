"""Curation image-serving router.

The pictures are files the engine writes into the store (``INTERFACE.md`` section 7): a route
computes the file's key, has the engine write it once when it is missing, and sends it.

- ``GET {prefix}/images/{image_id}/file``       — the stored original, or the photo at most ``max_dim`` long
- ``GET {prefix}/images/{image_id}/thumbnail``  — whole-frame thumbnail of an image
- ``GET {prefix}/crops/{id}/thumbnail``         — the item's crop
- ``GET {prefix}/crops/{id}/preview``           — the item's crop with padding and a size bound
- ``GET {prefix}/crops/{id}/preview_box``       — where the item's box sits inside that preview
- ``GET {prefix}/crops/{id}/region_thumbnail``  — the crop of one region box

Exports **two** routers — ``router`` (images) and ``crops_router``
(crops), registered separately in ``src/app/factory.py`` rather than nesting one
under the other.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response

from src.config import get_curation_config
from src.config.curation import CURATION_TAG
from src.config.project_context import current_project_id
from src.core.cache_headers import KEYED_PRIVATE, UNKEYED_PRIVATE
from src.core.db_session import DbSessionDep
from src.core.exceptions import RequestRejectedError
from src.core.untrusted_file import UNTRUSTED_FILE_HEADERS
from src.db.session import project_tx
from src.domain import derived_keys
from src.domain.preview_geometry import box_in_preview
from src.routers.curation._common_models import CacheKeyQ
from src.routers.curation._derived_send import protected, send_derived, send_stored_original
from src.schemas.curation.images import CropPreviewBox
from src.services.curation.derived_files import (
    DerivedPhoto,
    crop_store_key,
    crop_thumbnail_store_key,
    rendition_store_key,
    whole_frame_store_key,
)
from src.services.curation.image_serving import (
    derived_photo,
    find_crop,
    find_photo,
    find_region_box,
    resolve_crop_root,
    resolve_safe_path,
    source_missing_detail,
    stored_original_key,
)
from src.services.privacy.cover_redaction import plate_crops_covered


if TYPE_CHECKING:
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncSession


config = get_curation_config()


router = APIRouter(
    prefix='/images',
    tags=[f'{CURATION_TAG} - Images'],
)


# Shared headers for image responses: 1h private cache, and the headers that keep an SVG original from
# running script in this origin (a source folder's file is sent as it is, typed by its name).
_IMAGE_CACHE_HEADERS = {'Cache-Control': UNKEYED_PRIVATE, **UNTRUSTED_FILE_HEADERS}
# A url that carries ``c`` names the photo's content (``derived_keys.cache_key``): an edit gives a new
# url, so the bytes of this one never change and a browser may keep them for a year without asking
# again (RFC 8246; https://web.dev/articles/http-cache#versioned-urls).
_KEYED_IMAGE_CACHE_HEADERS = {
    'Cache-Control': KEYED_PRIVATE,
    **UNTRUSTED_FILE_HEADERS,
}


def _image_headers(c: str | None) -> dict[str, str]:
    """The cache headers of an image answer: immutable for a url with its content key, else one hour."""
    return _KEYED_IMAGE_CACHE_HEADERS if c else _IMAGE_CACHE_HEADERS


_PadParam = Annotated[
    float,
    Query(
        ge=0.0,
        le=2.0,
        description='Context added on every side, as a share of the box width and height.',
    ),
]
_MinSideParam = Annotated[
    int, Query(ge=32, le=2048, description='Enlarge the cut until its longest side is this.')
]
_MaxSideParam = Annotated[
    int, Query(ge=64, le=2048, description='Shrink the cut until its longest side is this.')
]


def _region_thumbnail_headers(content: str | None, bbox: Any, size: int | None) -> dict[str, str]:
    """Revalidate-every-time headers for a box close-up. The URL is only
    ``crop_id`` + ``box_id`` and a human can move the box, so a fixed
    max-age would show the old crop; the ETag names the photo's content, geometry and
    size, so an unmoved box is a cheap 304 and a moved one, or an edited photo, is a new body."""
    tag = hashlib.sha1(
        f'{content}|{list(bbox)}|{size}'.encode(), usedforsecurity=False
    ).hexdigest()[:16]
    return {'Cache-Control': 'no-cache', 'ETag': f'"{tag}"'}


def resolve_or_source_missing(path: str, root: Path) -> Path:
    """``resolve_safe_path`` with a not-found answer turned into the typed
    ``source_missing`` body so the frontend can name the unreachable root."""
    try:
        return resolve_safe_path(path, root)
    except RequestRejectedError as exc:
        if exc.status_code == 404:
            raise HTTPException(status_code=404, detail=source_missing_detail(root, path)) from exc
        raise


def source_in_place_response(
    image_path: str, headers: dict[str, str], *, filename: str | None = None
) -> FileResponse:
    """A photo read in place from its source folder, the typed ``source_missing`` 404 when the file is
    gone. The one place a route turns an image path into a local file."""
    path = resolve_or_source_missing(image_path, resolve_crop_root(image_path))
    return FileResponse(path, headers=headers, filename=filename)


async def _photo(session: AsyncSession, image_id: str) -> tuple[DerivedPhoto, tuple[int, int]]:
    """The bound project's photo ``image_id`` as the derived-file readers take it, with its stored
    size (404 for any other id, so a photo another project holds is neither readable nor
    distinguishable from a missing one)."""
    found = await find_photo(session, current_project_id(), image_id)
    return derived_photo(found), (found.width, found.height)


@router.get('/{image_id}/file', response_class=Response)
async def image_file(
    image_id: str,
    session: DbSessionDep,
    max_dim: Annotated[
        int | None,
        Query(
            ge=128,
            le=8192,
            description=(
                'Cap the longest edge at this many pixels: the smallest stored thumbnail that is '
                'at least this large up to 1600, above that a copy of the whole frame at this '
                f'size (at most {derived_keys.MAX_CUT_MAX_SIDE}). Omit for the stored original, untouched.'
            ),
        ),
    ] = None,
    c: CacheKeyQ = None,
) -> Response:
    """The clean pixels of an image, nothing drawn on them (a client draws the boxes
    `GET .../images/{image_id}` serves in image coordinates). Without `max_dim` the stored original
    file as it is; with it a JPEG the engine wrote once. A file that is not reachable answers the
    typed `source_missing` 404."""
    # the server ignores the value of `c`: the picture is named by the photo; it only picks the cache rule
    headers = _image_headers(c)
    photo, _size = await _photo(session, image_id)
    if max_dim is None:
        kept = stored_original_key(photo)
        if kept is not None:
            return await send_stored_original(kept, photo.image_path, headers, locked=photo.locked)
        # a source folder read in place
        return source_in_place_response(photo.image_path, protected(headers, locked=photo.locked))
    return await send_derived(
        whole_frame_store_key(photo, max_dim),
        photo.image_path,
        headers,
        'image render failed',
        locked=photo.locked,
    )


@router.get('/{image_id}/thumbnail', response_class=Response)
async def image_thumbnail(
    image_id: str,
    session: DbSessionDep,
    size: Annotated[
        int,
        Query(
            ge=32,
            le=derived_keys.RENDITIONS[-1].long_side,
            description='Longest edge of the thumbnail, in pixels, up to the largest stored one.',
        ),
    ] = 256,
    c: CacheKeyQ = None,
) -> Response:
    """The whole frame, with its aspect kept (so a box in image coordinates lands on the same
    place): the smallest stored thumbnail whose long side is at least `size`."""
    # the server ignores the value of `c`: the picture is named by the photo; it only picks the cache rule
    headers = _image_headers(c)
    photo, _size = await _photo(session, image_id)
    return await send_derived(
        rendition_store_key(photo, size),
        photo.image_path,
        headers,
        'thumbnail render failed',
        locked=photo.locked,
    )


# =============================================================================
# /crops/* — separate router so it can mount under its own prefix
# =============================================================================


crops_router = APIRouter(
    prefix='/crops',
    tags=[f'{CURATION_TAG} - Crops'],
)


async def _crop(
    session: AsyncSession, crop_id: str
) -> tuple[DerivedPhoto, list[float], tuple[int, int], int]:
    """The item's photo, its box, the photo's stored size and the item key."""
    found = await find_crop(session, current_project_id(), crop_id)
    photo = found.photo
    return derived_photo(photo), list(found.bbox), (photo.width, photo.height), found.item_key


@crops_router.get('/{crop_id}/thumbnail')
async def crop_thumbnail(
    crop_id: str,
    session: DbSessionDep,
    size: Annotated[
        int | None,
        Query(
            ge=32,
            le=1024,
            description=(
                'Longest edge of the thumbnail, in pixels: a copy of the crop the engine wrote '
                'once at this size. Omit for the crop at its own size.'
            ),
        ),
    ] = None,
    v: Annotated[
        int | None,
        Query(description='A digest of the item box: a cache key only, the server ignores it.'),
    ] = None,
    c: CacheKeyQ = None,
) -> Response:
    """The item's crop with its longest edge at most `size`, written by the engine once and kept; a
    crop that is not larger than `size`, and every crop without `size`, is the file the engine wrote
    when it found the object."""
    del c  # a cache key for the client: the picture is named by the photo
    del v  # a cache key for the client: the file is named by the box and the size
    photo, box, stored, _item = await _crop(session, crop_id)
    return await send_derived(
        _thumbnail_key(photo, box, size, stored),
        photo.image_path,
        _IMAGE_CACHE_HEADERS,
        'thumbnail render failed',
        locked=photo.locked,
    )


async def _thumbnail_key(
    photo: DerivedPhoto, box: list[float], size: int | None, stored: tuple[int, int]
) -> str:
    """The key of a crop at `size` (the photo's stored size matters only when there is one)."""
    return await crop_thumbnail_store_key(photo, box, size, None if size is None else stored)


def _preview_headers(content: str | None, bbox: Any, *params: object) -> dict[str, str]:
    """Revalidate-every-time headers for a preview: the URL names only the item, and a person can
    move its box or edit the photo, so the ETag names the photo's content, the box and every parameter."""
    tag = hashlib.sha1(
        f'{content}|{list(bbox)}|{params}'.encode(), usedforsecurity=False
    ).hexdigest()[:16]
    return {'Cache-Control': 'no-cache', 'ETag': f'"{tag}"'}


def _check_sides(min_side: int, max_side: int) -> None:
    if min_side > max_side:
        raise HTTPException(
            status_code=422,
            detail={
                'error': 'preview_sides',
                'message': f'min_side ({min_side}) is above max_side ({max_side})',
            },
        )


@crops_router.get('/{crop_id}/preview', response_class=Response)
async def crop_context_preview(
    crop_id: str,
    request: Request,
    session: DbSessionDep,
    pad: _PadParam = 0.6,
    min_side: _MinSideParam = 320,
    max_side: _MaxSideParam = 1024,
    v: Annotated[
        int | None,
        Query(description='A digest of the item box: a cache key only, the server ignores it.'),
    ] = None,
    c: CacheKeyQ = None,
) -> Response:
    """The item's box with its surroundings, scaled so its longest side is between `min_side` and
    `max_side`: a small box is enlarged, which a thumbnail never does.

    The cut is the box grown by `pad` of its size on every side (kept inside the image), written
    by the engine once and sent plain: `GET .../preview_box` says where the box sits inside it.
    The response is `no-cache` with an `ETag` of the image, the box and the parameters, so a moved
    box is a new body and an unmoved one a 304. `422 preview_sides` when `min_side` is above
    `max_side`.
    """
    del c  # a cache key for the client: the picture is named by the photo
    del v  # a cache key for the client: the ETag names the box
    _check_sides(min_side, max_side)
    photo, box, _stored, _item = await _crop(session, crop_id)
    headers = _preview_headers(photo.cache_key, box, pad, min_side, max_side)
    if request.headers.get('if-none-match') == headers['ETag']:
        return Response(status_code=304, headers=protected(headers, locked=photo.locked))
    return await send_derived(
        crop_store_key(photo, box, pad, min_side, max_side),
        photo.image_path,
        headers,
        'preview render failed',
        locked=photo.locked,
    )


@crops_router.get('/{crop_id}/preview_box', response_model=CropPreviewBox)
async def crop_preview_box(
    crop_id: str,
    session: DbSessionDep,
    pad: _PadParam = 0.6,
    min_side: _MinSideParam = 320,
    max_side: _MaxSideParam = 1024,
) -> CropPreviewBox:
    """Where the item's box sits inside `GET .../preview` with the same parameters: each edge as a
    share of the preview's width or height, for the client to draw the outline over the picture.
    """
    _check_sides(min_side, max_side)
    _photo, box, stored, _item = await _crop(session, crop_id)
    try:
        return CropPreviewBox(box=box_in_preview(box, *stored, pad))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@crops_router.get('/{crop_id}/region_thumbnail')
async def crop_region_thumbnail(
    crop_id: str,
    request: Request,
    session: DbSessionDep,
    box_id: Annotated[str | None, Query(description='The region box to render (required).')] = None,
    size: Annotated[
        int | None,
        Query(
            ge=32,
            le=derived_keys.RENDITIONS[-1].long_side,
            description=(
                'Longest edge of the thumbnail, in pixels: a copy of the crop the engine wrote '
                'once at this size. Omit for the crop at its own size.'
            ),
        ),
    ] = None,
    c: CacheKeyQ = None,
) -> Response:
    """The crop of one region box of the item with its longest edge at most `size` (written by the
    engine once and kept; the crop at its own size without `size`).

    Used by the region-verification UI in the labeler. ``box_id`` names
    the box (422 ``box_id_required`` without it, 404 ``unknown_box_id``
    for a box the crop does not hold); any state renders, a rejected box
    included, since a rejected box is still reviewable. The ``ETag`` includes
    the box's own coordinates, so a later edit or re-detection that changes
    the box never serves a stale image; the response is ``no-cache`` and a
    matching ``If-None-Match`` gets a 304. In a library, while the in-app action of plates is ``blur`` or
    ``hide``, no crop is served: 404 ``crop_withheld``. A workspace is never covered.
    """
    del c  # a cache key for the client: the picture is named by the photo
    if not box_id:
        raise HTTPException(
            status_code=422, detail={'error': 'box_id_required', 'message': 'box_id is required'}
        )
    project = current_project_id()
    async with project_tx(session, project):
        withheld = await plate_crops_covered(session, project)
    if withheld:
        raise RequestRejectedError(
            404,
            {
                'error': 'crop_withheld',
                'message': 'plate crops are not shown while plates are blurred or covered',
            },
        )
    photo, _box, stored, item_key = await _crop(session, crop_id)
    region_bbox = await find_region_box(session, current_project_id(), item_key, box_id)
    if region_bbox is None:
        raise HTTPException(
            status_code=404,
            detail={'error': 'unknown_box_id', 'message': f'the item has no box {box_id!r}'},
        )

    headers = _region_thumbnail_headers(photo.cache_key, region_bbox, size)
    if request.headers.get('if-none-match') == headers['ETag']:
        return Response(status_code=304, headers=protected(headers, locked=photo.locked))
    return await send_derived(
        _thumbnail_key(photo, list(region_bbox), size, stored),
        photo.image_path,
        headers,
        'region thumbnail render failed',
        locked=photo.locked,
    )


__all__ = ['crops_router', 'router']
