"""Send a file with byte ranges: Starlette's ``FileResponse`` answers ``Range`` (RFC 9110 section 14: ``206``,
``416`` with ``Content-Range: bytes */N``, ``If-Range``, ``ETag``). The only addition is that a request with
more than one range is answered for its first range alone (RFC 9110 14.2: a server may ignore or reject a
range header; a media element asks for one range), so a client can never make the server build a multipart
body.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from starlette.responses import FileResponse


if TYPE_CHECKING:
    from starlette.types import Receive, Scope, Send


def first_range_scope(scope: Scope) -> Scope:
    """``scope`` with a multi-range ``Range`` header cut to its first range; any other scope as it is."""
    headers: list[Any] = []
    changed = False
    for name, value in scope['headers']:
        many = name == b'range' and b',' in value
        changed = changed or many
        headers.append((name, value.split(b',', 1)[0].strip() if many else value))
    return {**scope, 'headers': headers} if changed else scope


class SingleRangeFileResponse(FileResponse):
    """A ``FileResponse`` that answers the first range of a multi-range request.

    Starlette reads and sends a file ``chunk_size`` bytes at a time (64 KiB by default), one ASGI
    message and one thread hop each. A video range is megabytes, so the larger chunk costs about
    a third of the CPU per byte (measured on 64 MB through the app's two ``BaseHTTPMiddleware``
    layers: 0.50 s against 0.14 s) and leaves the event loop to the next request's first byte.
    """

    chunk_size = 1024 * 1024

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await super().__call__(first_range_scope(scope), receive, send)
