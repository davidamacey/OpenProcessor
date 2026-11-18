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

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response

from src.config import get_curation_config, get_region_fields
from src.core.dependencies import get_curation_opensearch as _raw_opensearch_dep
from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.domain import derived_keys
from src.domain.preview_geometry import box_in_preview
from src.domain.region_boxes import read_boxes
from src.routers._errors import server_error
from src.schemas.curation.images import CropPreviewBox
from src.services.curation.derived_files import (
    DerivedBusyError,
    DerivedPhoto,
    DerivedRenderError,
    crop_store_key,
    crop_thumbnail_store_key,
    rendition_store_key,
    served_file,
    whole_frame_store_key,
)
from src.services.curation.image_detail import image_source
from src.services.curation.image_serving import (
    _fetch_crop,
    resolve_crop_root,
    resolve_safe_path,
    source_missing_detail,
)


if TYPE_CHECKING:
    from collections.abc import Awaitable
    from pathlib import Path


OpenSearchDep = Annotated[Any, Depends(_raw_opensearch_dep)]


logger = get_logger(__name__)

config = get_curation_config()


router = APIRouter(
    prefix='/images',
    tags=[f'{config.api_tag} - Images'],
)


# Shared headers for image responses — 1h cache, public.
_IMAGE_CACHE_HEADERS = {'Cache-Control': 'public, max-age=3600'}
_BUSY_DETAIL = 'the image engine is busy; retry shortly'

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


def _region_thumbnail_headers(image_path: Any, bbox: Any, size: int | None) -> dict[str, str]:
    """Revalidate-every-time headers for a box close-up. The URL is only
    ``crop_id`` + ``box_id`` and a human can move the box, so a fixed
    max-age would show the old crop; the ETag names the image, geometry and
    size, so an unmoved box is a cheap 304 and a moved one is a new body."""
    tag = hashlib.sha1(
        f'{image_path}|{list(bbox)}|{size}'.encode(), usedforsecurity=False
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


def _source_missing(image_path: str) -> HTTPException:
    return HTTPException(
        status_code=404, detail=source_missing_detail(resolve_crop_root(image_path), image_path)
    )


async def _send_derived(
    key_of: Awaitable[str], image_path: str, headers: dict[str, str], failure: str
) -> Response:
    """Send the derived file ``key_of`` names. A miss makes the engine write it first: the typed
    ``source_missing`` 404 when the original is gone, 400 for a box or size the key rule refuses,
    503 with ``Retry-After`` when the engine is busy, 500 when it could not write the file."""
    try:
        key = await key_of
    except FileNotFoundError as exc:
        raise _source_missing(image_path) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DerivedBusyError as exc:
        logger.warning('derived_file_busy', image_path=image_path, error=str(exc))
        raise HTTPException(
            status_code=503, detail=_BUSY_DETAIL, headers={'Retry-After': str(exc.retry_after)}
        ) from exc
    except DerivedRenderError as exc:
        raise server_error(500, failure, exc) from exc
    return FileResponse(served_file(key), media_type='image/jpeg', headers=headers)


async def _stored_size(opensearch: Any, image_id: str) -> tuple[int, int] | None:
    """The photo's stored ``(width, height)``, ``None`` when its document holds no size."""
    size = await image_source(opensearch, image_id, ['width', 'height']) or {}
    width, height = size.get('width'), size.get('height')
    return (int(width), int(height)) if width and height else None


async def _photo(opensearch: Any, image_id: str) -> DerivedPhoto:
    """The bound project's image ``image_id`` as the derived-file readers take it (404 for any
    other id, so an image another project ingested is neither readable nor distinguishable from a
    missing one)."""
    src = await image_source(opensearch, image_id, ['image_path'])
    if src is None or not src.get('image_path'):
        raise HTTPException(status_code=404, detail=f'image not found: {image_id}')
    return DerivedPhoto(image_id, str(src['image_path']))


@router.get('/{image_id}/file', response_class=Response)
async def image_file(
    image_id: str,
    opensearch: OpenSearchDep,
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
) -> Response:
    """The clean pixels of an image, nothing drawn on them (a client draws the boxes
    `GET .../images/{image_id}` serves in image coordinates). Without `max_dim` the stored original
    file as it is; with it a JPEG the engine wrote once. A file that is not reachable answers the
    typed `source_missing` 404."""
    photo = await _photo(opensearch, image_id)
    if max_dim is None:
        path = resolve_or_source_missing(photo.image_path, resolve_crop_root(photo.image_path))
        return FileResponse(path, headers=_IMAGE_CACHE_HEADERS)
    return await _send_derived(
        whole_frame_store_key(photo, max_dim),
        photo.image_path,
        _IMAGE_CACHE_HEADERS,
        'image render failed',
    )


@router.get('/{image_id}/thumbnail', response_class=Response)
async def image_thumbnail(
    image_id: str,
    opensearch: OpenSearchDep,
    size: Annotated[
        int, Query(ge=32, le=512, description='Longest edge of the thumbnail, in pixels.')
    ] = 256,
) -> Response:
    """The whole frame, with its aspect kept (so a box in image coordinates lands on the same
    place): the smallest stored thumbnail whose long side is at least `size`."""
    photo = await _photo(opensearch, image_id)
    return await _send_derived(
        rendition_store_key(photo, size),
        photo.image_path,
        _IMAGE_CACHE_HEADERS,
        'thumbnail render failed',
    )


# =============================================================================
# /crops/* — separate router so it can mount under its own prefix
# =============================================================================


crops_router = APIRouter(
    prefix='/crops',
    tags=[f'{config.api_tag} - Crops'],
)


def _crop_photo(crop_doc: dict[str, Any]) -> DerivedPhoto:
    """The photo an item belongs to, as the derived-file readers take it."""
    image_id, image_path = crop_doc.get('image_id'), crop_doc.get('image_path')
    if not image_id or not image_path:
        raise HTTPException(status_code=500, detail='crop is missing image_id or image_path')
    return DerivedPhoto(str(image_id), str(image_path))


def _crop_box(crop_doc: dict[str, Any]) -> list[float]:
    bbox_norm = crop_doc.get('bbox_norm')
    if not bbox_norm or len(bbox_norm) != 4:
        raise HTTPException(status_code=500, detail='crop has invalid bbox_norm')
    return list(bbox_norm)


@crops_router.get('/{crop_id}/thumbnail')
async def crop_thumbnail(
    crop_id: str,
    opensearch: OpenSearchDep,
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
        Query(description='The item `geometry_revision`: a cache key only, the server ignores it.'),
    ] = None,
) -> Response:
    """The item's crop with its longest edge at most `size`, written by the engine once and kept; a
    crop that is not larger than `size`, and every crop without `size`, is the file the engine wrote
    when it found the object."""
    del v  # a cache key for the client: the file is named by the box and the size
    crop = await _fetch_crop(crop_id, opensearch)
    photo, box = _crop_photo(crop), _crop_box(crop)
    return await _send_derived(
        _thumbnail_key(opensearch, photo, box, size),
        photo.image_path,
        _IMAGE_CACHE_HEADERS,
        'thumbnail render failed',
    )


async def _thumbnail_key(
    opensearch: Any, photo: DerivedPhoto, box: list[float], size: int | None
) -> str:
    """The key of a crop at `size`; the photo's stored size is read only when there is a `size`."""
    photo_size = None if size is None else await _stored_size(opensearch, photo.image_id)
    return await crop_thumbnail_store_key(photo, box, size, photo_size)


def _preview_headers(image_path: Any, bbox: Any, *params: object) -> dict[str, str]:
    """Revalidate-every-time headers for a preview: the URL names only the item, and a person can
    move its box, so the ETag names the image, the box and every parameter."""
    tag = hashlib.sha1(
        f'{image_path}|{list(bbox)}|{params}'.encode(), usedforsecurity=False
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
    opensearch: OpenSearchDep,
    pad: _PadParam = 0.6,
    min_side: _MinSideParam = 320,
    max_side: _MaxSideParam = 1024,
) -> Response:
    """The item's box with its surroundings, scaled so its longest side is between `min_side` and
    `max_side`: a small box is enlarged, which a thumbnail never does.

    The cut is the box grown by `pad` of its size on every side (kept inside the image), written
    by the engine once and sent plain: `GET .../preview_box` says where the box sits inside it.
    The response is `no-cache` with an `ETag` of the image, the box and the parameters, so a moved
    box is a new body and an unmoved one a 304. `422 preview_sides` when `min_side` is above
    `max_side`.
    """
    _check_sides(min_side, max_side)
    crop = await _fetch_crop(crop_id, opensearch)
    photo, box = _crop_photo(crop), _crop_box(crop)
    headers = _preview_headers(photo.image_path, box, pad, min_side, max_side)
    if request.headers.get('if-none-match') == headers['ETag']:
        return Response(status_code=304, headers=headers)
    return await _send_derived(
        crop_store_key(photo, box, pad, min_side, max_side),
        photo.image_path,
        headers,
        'preview render failed',
    )


@crops_router.get('/{crop_id}/preview_box', response_model=CropPreviewBox)
async def crop_preview_box(
    crop_id: str,
    opensearch: OpenSearchDep,
    pad: _PadParam = 0.6,
    min_side: _MinSideParam = 320,
    max_side: _MaxSideParam = 1024,
) -> CropPreviewBox:
    """Where the item's box sits inside `GET .../preview` with the same parameters: each edge as a
    share of the preview's width or height, for the client to draw the outline over the picture.
    `409 image_size_unknown` when the photo's stored size is missing."""
    _check_sides(min_side, max_side)
    crop = await _fetch_crop(crop_id, opensearch)
    photo, box = _crop_photo(crop), _crop_box(crop)
    stored = await _stored_size(opensearch, photo.image_id)
    if stored is None:
        raise HTTPException(
            status_code=409,
            detail={
                'error': 'image_size_unknown',
                'message': 'the photo has no stored size, so the box cannot be placed',
            },
        )
    try:
        return CropPreviewBox(box=box_in_preview(box, *stored, pad))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@crops_router.get('/{crop_id}/region_thumbnail')
async def crop_region_thumbnail(
    crop_id: str,
    request: Request,
    opensearch: OpenSearchDep,
    box_id: Annotated[str | None, Query(description='The region box to render (required).')] = None,
    size: Annotated[
        int | None,
        Query(
            ge=32,
            le=512,
            description=(
                'Longest edge of the thumbnail, in pixels: a copy of the crop the engine wrote '
                'once at this size. Omit for the crop at its own size.'
            ),
        ),
    ] = None,
) -> Response:
    """The crop of one region box of the item with its longest edge at most `size` (written by the
    engine once and kept; the crop at its own size without `size`).

    Used by the region-verification UI in the labeler. ``box_id`` names
    the box (422 ``box_id_required`` without it, 404 ``unknown_box_id``
    for a box the crop does not hold); any state renders, a rejected box
    included, since a rejected box is still reviewable. The ``ETag`` includes
    the box's own coordinates, so a later edit or re-detection that changes
    the box never serves a stale image; the response is ``no-cache`` and a
    matching ``If-None-Match`` gets a 304.
    """
    if not box_id:
        raise HTTPException(
            status_code=422, detail={'error': 'box_id_required', 'message': 'box_id is required'}
        )
    crop = await _fetch_crop(crop_id, opensearch)
    region_bbox = next(
        (b.bbox_norm for b in read_boxes(crop, get_region_fields()) if b.box_id == box_id), None
    )
    if region_bbox is None:
        raise HTTPException(
            status_code=404,
            detail={'error': 'unknown_box_id', 'message': f'the item has no box {box_id!r}'},
        )

    photo = _crop_photo(crop)
    headers = _region_thumbnail_headers(photo.image_path, region_bbox, size)
    if request.headers.get('if-none-match') == headers['ETag']:
        return Response(status_code=304, headers=headers)
    return await _send_derived(
        _thumbnail_key(opensearch, photo, list(region_bbox), size),
        photo.image_path,
        headers,
        'region thumbnail render failed',
    )


__all__ = ['crops_router', 'router']
