"""Send a stored file the way the front proxy can take it: nginx serves the bytes, the API only answers.

Cropwright's nginx sends ``X-Accel-Support: x-accel-redirect`` on every API request it proxies (and clears the
client's own value). When that header is there, a route that has done all its checks answers ``200`` with an
empty body and an ``X-Accel-Redirect`` header naming the file's internal nginx path; nginx drops the body, keeps
``Content-Type``, ``Content-Disposition`` and ``Cache-Control``, and serves the file itself from disk with its own
``ETag``, ``Last-Modified`` and byte ranges (``ngx_http_proxy_module``, ``proxy_ignore_headers``; ``internal`` in
``ngx_http_core_module``). Without the header, or for a key no nginx mount holds, the file is streamed as
before (:class:`SingleRangeFileResponse`). A ``store/...`` file of a bucket store has no path and no nginx
mount: it is named to the Rust front by key, which sends it (:func:`send_stored_file`).

The internal path comes from the storage key only (:func:`src.domain.accel_paths.internal_uri`), never from the
request, and the key is the one the file path was built from, so the two name the same file.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import Response

from src.config.storage import store_is_bucket
from src.core.store_response import store_response
from src.domain import accel_paths
from src.domain.storage_keys import STORE_ROOT, parse_key
from src.domain.stored_file import StoredFile
from src.routers.curation._range_send import SingleRangeFileResponse


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from fastapi import Request


def accel_supported(request: Request) -> bool:
    """Whether the proxy in front says it can serve an internal path (its token, exactly)."""
    return request.headers.get(accel_paths.SUPPORT_HEADER) == accel_paths.SUPPORT_TOKEN


def send_stored_file(
    request: Request,
    key: str,
    path: Path | None,
    *,
    media_type: str,
    headers: Mapping[str, str],
    filename: str | None = None,
) -> Response:
    """The file ``key`` names (``path`` is where the API sees it): an ``X-Accel-Redirect`` answer for nginx, or
    the streamed file with byte ranges. ``filename`` makes the answer ``inline`` with that name.

    With a bucket store a ``store/...`` file has no path: the answer names the key to the Rust front
    (:func:`src.core.store_response.store_response`), which sends the object and the byte range, and
    ``path`` may be ``None``.

    Raises:
        ValueError: ``key`` is not a safe storage key (a redirect is only built for a key that is).
    """
    by_key = path is None or (store_is_bucket() and parse_key(key).root == STORE_ROOT)
    # FileResponse reads the file when it is sent, never in __init__: for a key it only builds the headers.
    streamed = SingleRangeFileResponse(
        key if path is None or by_key else path,
        media_type=media_type,
        headers=headers,
        filename=filename,
        content_disposition_type='inline',
    )
    if by_key:
        return store_response(StoredFile(key, media_type, dict(streamed.headers)))
    uri = accel_paths.internal_uri(key) if accel_supported(request) else None
    if uri is None:
        return streamed
    return Response(b'', headers={**streamed.headers, accel_paths.REDIRECT_HEADER: uri})
