"""The ASGI middleware that holds the Python API to the maintenance file.

The Rust front already answers the 503 for requests from outside; this is for the calls that reach the
API inside the network (a worker, a script, a test) and for an install run without the front. It is a
plain ASGI middleware, not ``BaseHTTPMiddleware``, so a streamed answer is not buffered
(https://starlette.dev/middleware/#pure-asgi-middleware). It sits inside the CORS middleware, so the
503 carries the CORS headers a browser needs to read it, and a CORS preflight is passed on: the CORS
middleware answers it before this one sees it.

The state comes from ``read_state`` (one ``stat`` at most once a second per process, cached between);
the rules and the body come from ``src/domain/maintenance.py``, the same ones the Rust front reads.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from src.domain.maintenance import RETRY_AFTER_S, refusal_body, refuses
from src.utils.maintenance_state import read_state


if TYPE_CHECKING:
    from starlette.types import ASGIApp, Receive, Scope, Send


def _is_preflight(method: str, headers: Headers) -> bool:
    return (
        method == 'OPTIONS' and 'origin' in headers and 'access-control-request-method' in headers
    )


class MaintenanceMiddleware:
    """Answer 503 to what the install's maintenance level refuses, before any route runs."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return
        state = read_state().state
        method = scope['method']
        if state.level != 'off' and refuses(
            state.level,
            method,
            scope['path'],
            preflight=_is_preflight(method, Headers(scope=scope)),
        ):
            response = JSONResponse(
                refusal_body(state), status_code=503, headers={'Retry-After': str(RETRY_AFTER_S)}
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)
