"""What a share answers with a picture or a file: the response helpers every share route calls (chapter 15
INTERFACE section 6).

A picture of a share passes the share rule first (``files.shared_source``: a photo outside the share or not
shared now is the one 404 before any byte), then goes out through the one sender of stored pictures
(``send_derived``, ``send_stored_original``). Those answer with bodies that name the server's file path and
source root (``source_missing`` and ``source_changed``): none of that leaves here. A missing or changed
original is the one 404, an engine that is busy, down or failing is 503 ``share_picture_busy`` with
``Retry-After`` and nothing else. Share pictures are ``private, max-age=600`` and carry the headers that stop a
browser from running a user's file; share JSON is ``no-store``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal

from fastapi import HTTPException
from fastapi.responses import Response

from src.core.exceptions import RequestRejectedError
from src.core.store_response import content_disposition
from src.core.untrusted_file import UNTRUSTED_FILE_HEADERS
from src.domain.derived_keys import MAX_CUT_MAX_SIDE
from src.domain.share_words import KEEP
from src.routers.curation._derived_send import protected, send_derived, send_stored_original
from src.routers.curation.images import source_in_place_response
from src.routers.curation.library_photos import PREVIEW_SIDE
from src.schemas.curation.config_common import error_body
from src.services.curation.derived_files import rendition_store_key, whole_frame_store_key
from src.services.curation.image_serving import derived_photo, stored_original_key
from src.services.sharing import files, views
from src.services.sharing.refusals import not_found


if TYPE_CHECKING:
    from src.services.curation.derived_files import DerivedPhoto
    from src.services.sharing.guard import ShareScope

PictureKind = Literal['thumbnail', 'preview', 'full']
PICTURE_HEADERS: Final = {'Cache-Control': 'private, max-age=600', **UNTRUSTED_FILE_HEADERS}
NO_STORE: Final = 'no-store'
THUMBNAIL_SIZES: Final = (256, 512)
BUSY_WORDS: Final = 'The picture is not ready. Try again in a moment.'
DEFAULT_RETRY_S: Final = 5


def set_no_store(response: Response) -> None:
    """Share JSON is never kept: a revoked link or a removed person must stop at the next request."""
    response.headers['Cache-Control'] = NO_STORE


def _busy(retry_after: str | None) -> HTTPException:
    return HTTPException(
        status_code=503,
        detail=error_body('share_picture_busy', BUSY_WORDS),
        headers={'Retry-After': retry_after or str(DEFAULT_RETRY_S)},
    )


def _share_answer(exc: HTTPException) -> Exception:
    """The share's answer to a failure of the sender: no path, no root, no engine detail."""
    if exc.status_code in (404, 409):
        return not_found('source_unavailable')
    return _busy((exc.headers or {}).get('Retry-After'))


async def send_picture(
    scope: ShareScope, image_id: str, kind: PictureKind, *, size: int = THUMBNAIL_SIZES[0]
) -> Response:
    """A thumbnail (256 or 512 on the long side), the 1600 px preview or the whole frame up to 8192 of a photo
    of the share.

    Raises:
        RequestRejectedError: the photo is not in the share or its file is gone (the one 404).
        HTTPException: 503 ``share_picture_busy`` while the image engine cannot write the picture.
    """
    photo = derived_photo((await files.shared_source(scope, image_id)).photo)
    key = {
        'thumbnail': lambda: rendition_store_key(
            photo, THUMBNAIL_SIZES[-1] if size > THUMBNAIL_SIZES[0] else THUMBNAIL_SIZES[0]
        ),
        'preview': lambda: rendition_store_key(photo, PREVIEW_SIDE),
        'full': lambda: whole_frame_store_key(photo, MAX_CUT_MAX_SIDE),
    }[kind]()
    try:
        return await send_derived(
            key, photo.image_path, PICTURE_HEADERS, f'{kind} render failed', locked=photo.locked
        )
    except HTTPException as exc:
        raise _share_answer(exc) from None


def _download_name(image_id: str) -> str:
    return f'photo-{image_id[:8]}.jpg'


async def send_download(scope: ShareScope, image_id: str) -> Response:
    """A photo as a file, only when the share allows downloads. ``keep`` sends the original as stored (or read
    in place from its source folder) under its own name, and only while the library's location policy lets the
    original's position leave it; any other choice sends the whole frame at the photo's long side, capped at
    8192, with no metadata, named ``photo-<n>.jpg``.

    Raises:
        RequestRejectedError: downloads are off, or the photo is not in the share, or its file is gone.
    """
    if not scope.allow_download:
        raise not_found('download_off')
    source = await files.shared_source(scope, image_id)
    photo = derived_photo(source.photo)
    policy = await views.location_policy(scope)
    try:
        if scope.details == KEEP and policy == 'store':
            return await _original(photo, source.file_name)
        long_side = min(max(source.photo.width, source.photo.height), MAX_CUT_MAX_SIDE)
        headers = {
            **PICTURE_HEADERS,
            'Content-Disposition': content_disposition(_download_name(image_id)),
        }
        return await send_derived(
            whole_frame_store_key(photo, long_side),
            photo.image_path,
            headers,
            'download render failed',
            locked=photo.locked,
        )
    except HTTPException as exc:
        raise _share_answer(exc) from None
    except RequestRejectedError:
        raise not_found('source_unavailable') from None


async def _original(photo: DerivedPhoto, name: str) -> Response:
    """The original under its own name: a kept file by its store key, else the source file in place."""
    headers = {**PICTURE_HEADERS, 'Content-Disposition': content_disposition(name)}
    kept = stored_original_key(photo)
    if kept is not None:
        return await send_stored_original(kept, photo.image_path, headers, locked=photo.locked)
    return source_in_place_response(
        photo.image_path, protected(PICTURE_HEADERS, locked=photo.locked), filename=name
    )
