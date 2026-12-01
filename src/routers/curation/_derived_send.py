"""The one sender of a stored picture: the image routes and the library preview both answer through it.

A derived file or a kept original is named to the Rust front by key (``store_response``); the front sends
the object from a folder or a bucket, so no route here holds a path or the bytes.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from fastapi import HTTPException

from src.core.logging import get_logger
from src.core.store_response import store_response
from src.core.untrusted_file import UNTRUSTED_FILE_HEADERS
from src.domain.stored_file import StoredFile
from src.routers._errors import server_error
from src.schemas.curation.config_common import error_body
from src.services.curation.derived_files import (
    DerivedBusyError,
    DerivedRenderError,
    DerivedSourceChangedError,
    derived_stored_file,
)
from src.services.curation.image_serving import (
    source_changed_detail,
    source_missing_detail_for,
    stored_original_present,
)


if TYPE_CHECKING:
    from collections.abc import Awaitable, Mapping

    from fastapi.responses import Response


logger = get_logger(__name__)

_BUSY_MESSAGE = 'The image engine is busy. Trying again shortly.'
_DOWN_MESSAGE = 'The image engine is not running. Start it, or ask the administrator.'
# A kept original is named by its content hash: the file has no extension to say what it is.
_ORIGINAL_MEDIA_TYPE = 'application/octet-stream'
# A locked photo's bytes and tiles are never kept: the immutable header they had would outlive Lock in the browser.
NO_STORE_HEADERS = {'Cache-Control': 'no-store', 'Vary': 'Cookie'}


def protected(headers: Mapping[str, str], *, locked: bool) -> dict[str, str]:
    """``headers`` as the answer carries them: the cache rules of a locked photo replace the file's own."""
    return {**headers, **NO_STORE_HEADERS} if locked else dict(headers)


def source_missing(image_path: str) -> HTTPException:
    """The typed ``source_missing`` 404 for a file whose original is gone."""
    return HTTPException(status_code=404, detail=source_missing_detail_for(image_path))


async def send_derived(
    key_of: Awaitable[str],
    image_path: str,
    headers: dict[str, str],
    failure: str,
    *,
    locked: bool = False,
) -> Response:
    """Send the derived file ``key_of`` names. A miss makes the engine write it first: the typed
    ``source_missing`` 404 when the original is gone, the typed ``source_changed`` 409 when the original is no longer the ingested file,
    400 for a box or size the key rule refuses,
    503 with ``Retry-After`` and the typed ``image_engine_busy`` (full) or ``image_engine_unavailable``
    (not running), 500 when it could not write the file."""
    try:
        key = await key_of
    except FileNotFoundError as exc:
        raise source_missing(image_path) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DerivedBusyError as exc:
        logger.warning('derived_file_busy', image_path=image_path, error=str(exc))
        detail = (
            error_body('image_engine_unavailable', _DOWN_MESSAGE)
            if exc.engine_down
            else error_body('image_engine_busy', _BUSY_MESSAGE)
        )
        raise HTTPException(
            status_code=503, detail=detail, headers={'Retry-After': str(exc.retry_after)}
        ) from exc
    except DerivedSourceChangedError as exc:
        raise HTTPException(status_code=409, detail=source_changed_detail(image_path)) from exc
    except DerivedRenderError as exc:
        raise server_error(500, failure, exc) from exc
    return store_response(derived_stored_file(key, protected(headers, locked=locked)))


async def send_stored_original(
    key: str, image_path: str, headers: dict[str, str], *, locked: bool = False
) -> Response:
    """Send the kept original ``key`` names; the typed ``source_missing`` 404 when the store no
    longer holds it. The file is the user's: it is sent with the headers that stop a browser from running it."""
    if not await asyncio.to_thread(stored_original_present, key):
        raise source_missing(image_path)
    return store_response(
        StoredFile(
            key,
            _ORIGINAL_MEDIA_TYPE,
            {**protected(headers, locked=locked), **UNTRUSTED_FILE_HEADERS},
        )
    )
