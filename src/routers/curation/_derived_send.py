"""The one sender of a derived file: the image routes and the library preview both answer through it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import HTTPException
from fastapi.responses import FileResponse

from src.core.logging import get_logger
from src.routers._errors import server_error
from src.schemas.curation.config_common import error_body
from src.services.curation.derived_files import (
    DerivedBusyError,
    DerivedRenderError,
    DerivedSourceChangedError,
    served_file,
)
from src.services.curation.image_serving import source_changed_detail, source_missing_detail_for


if TYPE_CHECKING:
    from collections.abc import Awaitable

    from fastapi.responses import Response


logger = get_logger(__name__)

_BUSY_MESSAGE = 'The image engine is busy. Trying again shortly.'
_DOWN_MESSAGE = 'The image engine is not running. Start it, or ask the administrator.'


def source_missing(image_path: str) -> HTTPException:
    """The typed ``source_missing`` 404 for a file whose original is gone."""
    return HTTPException(status_code=404, detail=source_missing_detail_for(image_path))


async def send_derived(
    key_of: Awaitable[str], image_path: str, headers: dict[str, str], failure: str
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
    return FileResponse(served_file(key), media_type='image/jpeg', headers=headers)
