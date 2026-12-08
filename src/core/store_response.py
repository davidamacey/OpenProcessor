"""The answer for a stored file: Python names the object, the Rust front sends it.

A route that has done its checks answers ``200`` with an empty body, its own ``content-type``,
``cache-control``, ``etag`` and ``content-disposition``, and ``x-op-store-key: <key>`` in the Rust form
(Python's key without ``store/``). The front replaces the body with the object, whether the store is a
folder or a bucket, honours one byte range and answers ``404`` or ``503`` when it cannot read it
(``engine/crates/op_api/src/forward/store_file.rs``). It is the pattern nginx documents as ``X-Accel-Redirect``
(https://nginx.org/en/docs/http/ngx_http_core_module.html#internal), with the store in place of nginx's
mount. Python never holds the bytes and a bucket's credentials never leave the server.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from fastapi import Response
from fastapi.responses import FileResponse

from src.domain.storage_keys import STORE_ROOT, parse_key, rust_key


if TYPE_CHECKING:
    from src.domain.stored_file import StoredFile


_STORE_KEY_HEADER: Final = 'x-op-store-key'


def store_response(stored: StoredFile) -> Response:
    """The empty ``200`` that names ``stored`` for the front.

    Raises:
        ValueError: ``stored.key`` is not a safe ``store/...`` key of a file (a ``source/...`` key is
            sent by the route itself).
    """
    parsed = parse_key(stored.key)
    if parsed.root != STORE_ROOT or not parsed.parts:
        raise ValueError(f'not a file of the store: {stored.key!r}')
    return Response(
        b'',
        media_type=stored.media_type,
        headers={**stored.headers, _STORE_KEY_HEADER: rust_key(stored.key)},
    )


def content_disposition(filename: str, disposition: str = 'attachment') -> str:
    """The ``content-disposition`` value ``FileResponse`` builds for ``filename`` (``filename*`` with
    percent-encoding for a name that needs it), for a stored file whose answer has no ``FileResponse``."""
    built = FileResponse(filename, filename=filename, content_disposition_type=disposition)
    return built.headers['content-disposition']
