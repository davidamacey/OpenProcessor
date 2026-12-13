"""What a share answers with a picture or a file: the response helpers every share route calls (chapter 15
INTERFACE section 6).

A picture of a share passes the share rule first (``files.shared_source``: a photo outside the share or not
shared now is the one 404 before any byte), then goes out through the one sender of stored pictures
(``send_derived``, ``send_stored_original``). Those answer with bodies that name the server's file path and
source root (``source_missing`` and ``source_changed``): none of that leaves here. A missing or changed
original is the one 404, an engine that is busy, down or failing is 503 ``share_picture_busy`` with
``Retry-After`` and nothing else. Share pictures are ``private, max-age=600`` and carry the headers that stop a
browser from running a user's file; share JSON is ``no-store``.

A picture is never sent unburned while a redaction applies (plan 15 section 4.10): before any byte the photo's burned
copy is asked for (:func:`src.services.privacy.outbound.resolve`). Where a face or plate is to be blurred or covered
the copy's file is sent (a ``keep`` download sends the burned whole frame instead of the original); while the copy is
not ready the answer is 409 ``redaction_pending`` with ``Retry-After`` and no picture at all, and a copy that could
not be made is 409 ``redaction_failed``. These two answers are raised outside :func:`_share_answer`, which turns a
sender's 409 into the one 404.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal

from fastapi import HTTPException
from fastapi.responses import Response

from src.config.project_context import current_project_key
from src.core.exceptions import RequestRejectedError
from src.core.store_response import content_disposition, store_response
from src.core.untrusted_file import UNTRUSTED_FILE_HEADERS
from src.domain.derived_keys import MAX_CUT_MAX_SIDE
from src.domain.outbound_keys import FULL, picture_key
from src.domain.picture_levels import PREVIEW_SIDE
from src.domain.redaction import FAILED_WORDS, PENDING_WORDS, RETRY_AFTER_S
from src.domain.share_words import KEEP
from src.routers.curation._derived_send import protected, send_derived, send_stored_original
from src.routers.curation.images import source_in_place_response
from src.schemas.curation.config_common import error_body
from src.services.curation.derived_files import (
    derived_stored_file,
    rendition_for,
    rendition_store_key,
    whole_frame_store_key,
)
from src.services.curation.image_serving import derived_photo, stored_original_key
from src.services.privacy import outbound
from src.services.sharing import files, views
from src.services.sharing.refusals import not_found


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.domain.redaction import Send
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


def _redaction_refusal(copy: outbound.Pending | outbound.Failed) -> HTTPException:
    """The 409 of a picture whose burned copy cannot be sent now: no picture, only the sentence and when to ask."""
    if isinstance(copy, outbound.Pending):
        return HTTPException(
            status_code=409,
            detail=error_body('redaction_pending', PENDING_WORDS[copy.reason]),
            headers={'Retry-After': str(DEFAULT_RETRY_S)},
        )
    return HTTPException(
        status_code=409,
        detail=error_body('redaction_failed', FAILED_WORDS[copy.reason]),
        headers={'Retry-After': str(RETRY_AFTER_S)},
    )


async def _burned(
    scope: ShareScope,
    source: files.SharedSource,
    sends: Send,
    file_name: str,
    headers: Mapping[str, str],
) -> Response | None:
    """The burned file ``file_name`` of the photo's copy when a redaction applies, ``None`` when none does (the
    caller sends as before).

    Raises:
        HTTPException: 409 ``redaction_pending`` or ``redaction_failed``: nothing is sent.
    """
    copy = await outbound.resolve(scope.project_id, source.photo, sends)
    if isinstance(copy, outbound.Unredacted):
        return None
    if not isinstance(copy, outbound.Ready):
        raise _redaction_refusal(copy)
    key = picture_key(current_project_key(), source.photo.image_id, copy.copy_id, file_name)
    return store_response(derived_stored_file(key, protected(headers, locked=source.photo.locked)))


def _thumbnail_file(size: int) -> str:
    """The file of the copy that serves a thumbnail of ``size``: the rendition the share sends today."""
    return f'{rendition_for(THUMBNAIL_SIZES[-1] if size > THUMBNAIL_SIZES[0] else THUMBNAIL_SIZES[0]).name}.jpg'


async def send_picture(
    scope: ShareScope, image_id: str, kind: PictureKind, *, size: int = THUMBNAIL_SIZES[0]
) -> Response:
    """A thumbnail (256 or 512 on the long side), the 1600 px preview or the whole frame up to 8192 of a photo
    of the share.

    Raises:
        RequestRejectedError: the photo is not in the share or its file is gone (the one 404).
        HTTPException: 503 ``share_picture_busy`` while the image engine cannot write the picture.
    """
    source = await files.shared_source(scope, image_id)
    burned = await _burned(
        scope,
        source,
        'share',
        {
            'thumbnail': _thumbnail_file(size),
            'preview': f'{rendition_for(PREVIEW_SIDE).name}.jpg',
            'full': f'{FULL}.jpg',
        }[kind],
        PICTURE_HEADERS,
    )
    if burned is not None:
        return burned
    photo = derived_photo(source.photo)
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
    burned = await _burned(
        scope,
        source,
        'share_file',
        f'{FULL}.jpg',
        {**PICTURE_HEADERS, 'Content-Disposition': content_disposition(_download_name(image_id))},
    )
    if burned is not None:
        return burned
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
