"""A client that leaves a server-sent event stream ends its request quietly.

FastAPI's SSE responses (``EventSourceResponse``, https://fastapi.tiangolo.com/tutorial/server-sent-events/)
run a keepalive task in an anyio task group. At teardown the receive end of its stream is closed before the
task is cancelled, so a task that is in its ``send`` raises ``BrokenResourceError`` out of the group, and an
ordinary disconnect is logged as an unhandled exception
(https://github.com/fastapi/fastapi/discussions/15725; still so in FastAPI 0.168.4). The error is raised in
FastAPI's task, not in the route's generator, so only the ASGI layer around the app can catch it.

This middleware goes innermost: ``BaseHTTPMiddleware`` further out collapses a group of one error.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import anyio
from starlette.datastructures import Headers

from src.core.logging import get_logger


if TYPE_CHECKING:
    from starlette.types import ASGIApp, Message, Receive, Scope, Send


logger = get_logger(__name__)

_CLOSED_STREAM = (anyio.BrokenResourceError, anyio.ClosedResourceError)


def _only_closed_streams(error: Exception) -> bool:
    if isinstance(error, ExceptionGroup):
        return (
            error.split(_CLOSED_STREAM)[1] is None
        )  # what is left after taking them out, nested too
    return isinstance(error, _CLOSED_STREAM)


class StreamDisconnectMiddleware:
    """Once the client of a ``text/event-stream`` response has sent ``http.disconnect``, the closed-stream
    errors of the teardown end the request at debug; every other error passes through."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return
        event_stream = False
        client_left = False

        async def watched_receive() -> Message:
            nonlocal client_left
            message = await receive()
            client_left = client_left or message['type'] == 'http.disconnect'
            return message

        async def watched_send(message: Message) -> None:
            nonlocal event_stream
            if message['type'] == 'http.response.start':
                content_type = Headers(raw=message['headers']).get('content-type', '')
                event_stream = content_type.startswith('text/event-stream')
            await send(message)

        try:
            await self.app(scope, watched_receive, watched_send)
        except Exception as error:
            if not (event_stream and client_left and _only_closed_streams(error)):
                raise
            logger.debug('event_stream_client_left')
