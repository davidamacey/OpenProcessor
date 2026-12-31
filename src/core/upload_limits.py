"""Upload size limits.

``MAX_FILE_SIZE_MB`` caps each uploaded file, not the request: a multi-file
route (``/ingest/upload`` takes up to 128 images) is bounded by the files it
carries. The body is refused early from its ``Content-Length`` only when it is
larger than the biggest request any route accepts
(:func:`request_exceeds_ceiling`); the per-file check runs once the form is
parsed (:func:`enforce_file_cap`). Both answer ``413`` with the same body,
naming the served cap. A route with a smaller cap of its own (GPX) raises
``UploadTooLargeError(cap_mb)`` and gets the same body naming that cap. A route
that takes larger files (:data:`OWN_CAPS`: a dataset archive, a model file, a
music file) is left out of the per-file check and enforces its cap itself.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile

from src.config import get_curation_config
from src.config.settings import get_settings
from src.core.logging import get_request_id
from src.services.curation.dataset_import.limits import upload_max_bytes


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


# Boundaries, part headers and the small form fields around the files.
MULTIPART_OVERHEAD_BYTES = 1024 * 1024
# A GPX file is parsed whole in memory, so it is bounded: a day of a 1 Hz logger is about 1 MB.
GPX_MAX_MB = 20
GPX_MAX_BYTES = GPX_MAX_MB * 1024 * 1024
# `/batch` routes take whole photo libraries.
BATCH_CEILING_BYTES = 10 * 1024 * 1024 * 1024
MODEL_MAX_MB = 500
MUSIC_MAX_BYTES = 64 * 1024 * 1024
"""The largest music file an upload may hold (a 6 minute track at 320 kbit/s is about 15 MiB)."""
OWN_CAPS: Final[Mapping[re.Pattern[str], Callable[[], int]]] = {
    re.compile(r'^/curation/projects/[^/]+/datasets/uploads$'): upload_max_bytes,
    re.compile(r'^/models/upload$'): lambda: MODEL_MAX_MB * 1024 * 1024,
    re.compile(r'^/curation/projects/[^/]+/library/music$'): lambda: MUSIC_MAX_BYTES,
}
"""The routes whose file may be larger than ``MAX_FILE_SIZE_MB``, by path, with the most bytes each accepts."""


def own_cap(path: str) -> int | None:
    """The bytes the route of ``path`` accepts in one file, when it has a cap of its own."""
    return next((cap() for pattern, cap in OWN_CAPS.items() if pattern.search(path)), None)


class UploadTooLargeError(Exception):
    """An uploaded file is larger than its cap: ``MAX_FILE_SIZE_MB``, or ``cap_mb`` when the
    route enforces a cap of its own (a GPX file, a model file)."""

    def __init__(self, cap_mb: int | None = None) -> None:
        super().__init__(cap_mb)
        self.cap_mb = cap_mb


def too_large_response(cap_mb: int | None = None) -> JSONResponse:
    """The ``413`` answer: the message and the cap the server is serving."""
    if cap_mb is None:
        cap_mb = get_settings().max_file_size_mb
    req_id = get_request_id()
    return JSONResponse(
        status_code=413,
        content={
            'detail': f'File too large. Maximum: {cap_mb}MB',
            'max_file_size_mb': cap_mb,
            'request_id': req_id,
        },
    )


async def upload_too_large_handler(_request: Request, exc: UploadTooLargeError) -> JSONResponse:
    return too_large_response(exc.cap_mb)


def _declared_bytes(request: Request) -> int | None:
    declared = request.headers.get('content-length')
    return int(declared) if declared and declared.isdigit() else None


def _form_ceiling() -> int:
    """The largest form of photos any route accepts."""
    cap = get_settings().max_file_size_bytes
    return max(cap, get_curation_config().upload_max_bytes_per_request) + MULTIPART_OVERHEAD_BYTES


def _media_type(request: Request) -> str:
    """The body's media type as Starlette reads it (``Request._get_form``): no parameters, letter case ignored
    (RFC 9110 section 8.3.1)."""
    return request.headers.get('content-type', '').split(';', 1)[0].strip().lower()


def _is_multipart(request: Request) -> bool:
    return _media_type(request) == 'multipart/form-data'


def sender_first(request: Request) -> bool:
    """Whether the sender is checked before the body is read: a form that does not say its length (chunked) or is
    larger than a form of photos. FastAPI reads a form whole before the sign-in check runs, and no form route is
    open to a sender without an account (a share's upload is received by the Rust front)."""
    if _media_type(request) not in ('multipart/form-data', 'application/x-www-form-urlencoded'):
        return False
    declared = _declared_bytes(request)
    return declared is None or declared > _form_ceiling()


def request_exceeds_ceiling(request: Request) -> bool:
    """Whether the declared body is larger than any upload this server accepts.

    A multipart body may carry many files, so it is bounded by the larger of
    one file (the route's own cap where it has one) and the byte total the
    curation upload route accepts; anything else (a JSON body) by one file's cap.
    """
    if '/batch' in request.url.path:
        ceiling = BATCH_CEILING_BYTES
    elif _is_multipart(request):
        own = own_cap(request.url.path)
        ceiling = max(_form_ceiling(), 0 if own is None else own + MULTIPART_OVERHEAD_BYTES)
    else:
        ceiling = get_settings().max_file_size_bytes
    declared = _declared_bytes(request)
    return declared is not None and declared > ceiling


async def enforce_file_cap(request: Request) -> None:
    """App-level dependency: refuse any uploaded file over ``MAX_FILE_SIZE_MB``, except on a route of
    :data:`OWN_CAPS`, which holds its file to its own cap.

    Runs after the form is parsed (FastAPI reads the body before it resolves
    dependencies), so ``request.form()`` is the cached parse, not a second one.
    """
    if not _is_multipart(request):
        return
    if own_cap(request.url.path) is not None:
        return
    cap = get_settings().max_file_size_bytes
    for _name, value in (await request.form()).multi_items():
        if isinstance(value, UploadFile) and (value.size or 0) > cap:
            raise UploadTooLargeError
