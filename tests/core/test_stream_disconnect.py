"""A client that leaves an event stream is not an error (:mod:`src.core.stream_disconnect`).

The app is the real one (``create_app``) behind a raw ASGI client that speaks the spec version uvicorn
reports (2.3) over a socket that takes each frame at once: FastAPI's keepalive task is then inside its
own ``send`` when the request is torn down. A slow ``send`` hides the race."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

import anyio
import pytest
from fastapi import FastAPI
from structlog.testing import capture_logs

from src.app.factory import create_app
from src.core.auth import authenticate
from src.core.stream_disconnect import StreamDisconnectMiddleware
from src.core.upload_limits import enforce_file_cap
from src.routers.curation import global_status
from src.routers.curation._event_streams import global_subscription, stream_guard
from src.services.events.sse import Frame


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from starlette.types import ASGIApp, Message, Receive, Scope, Send


EVENTS = '/curation/events'


async def get(app: ASGIApp, path: str, *, leave_after: int | None = None) -> list[Message]:
    """One ``GET`` of ``path``; with ``leave_after`` the client disconnects after that many body frames."""
    scope: dict[str, Any] = {
        'type': 'http',
        'asgi': {'version': '3.0', 'spec_version': '2.3'},
        'http_version': '1.1',
        'method': 'GET',
        'scheme': 'http',
        'path': path,
        'raw_path': path.encode(),
        'query_string': b'',
        'root_path': '',
        'headers': [(b'host', b'test')],
        'client': ('127.0.0.1', 50000),
        'server': ('test', 80),
    }
    gone = asyncio.Event()
    asked = False
    sent: list[Message] = []

    async def receive() -> Message:
        nonlocal asked
        if not asked:
            asked = True
            return {'type': 'http.request', 'body': b'', 'more_body': False}
        await gone.wait()
        return {'type': 'http.disconnect'}

    async def send(message: Message) -> None:
        sent.append(message)
        if leave_after is not None and len(sent) > leave_after:
            gone.set()
        await asyncio.sleep(0)

    async with asyncio.timeout(20):
        await app(scope, receive, send)
    return sent


def events_app(monkeypatch: pytest.MonkeyPatch, *, fail: bool = False) -> FastAPI:
    """The real app with the global event stream's collaborators replaced: a stream that never ends,
    or one that fails after its first frame."""

    async def frames(*_args: Any, **_kwargs: Any) -> AsyncIterator[Frame]:
        while True:
            yield Frame(event='tick', data={}, id='1-1')
            if fail:
                msg = 'the stream broke'
                raise RuntimeError(msg)

    async def nothing() -> None:
        return None

    monkeypatch.setattr(global_status, 'event_stream', frames)
    monkeypatch.setattr(global_status, 'acting_person', lambda: None)
    monkeypatch.setattr(global_status, 'current_principal', lambda _request: _Admin())
    app = create_app()
    for dependency in (authenticate, enforce_file_cap, global_subscription, stream_guard):
        app.dependency_overrides[dependency] = nothing
    return app


class _Admin:
    is_admin = True


def errors(records: list[logging.LogRecord], events: list[Any]) -> list[str]:
    """Every ERROR of the standard logging and of structlog."""
    found = [r.getMessage() for r in records if r.levelno >= logging.ERROR]
    return found + [str(e['event']) for e in events if e['log_level'] == 'error']


@pytest.mark.asyncio
async def test_a_client_that_leaves_an_event_stream_leaves_no_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app = events_app(monkeypatch)
    with capture_logs() as events:
        sent = await get(app, EVENTS, leave_after=3)
    assert sent[0]['status'] == 200
    assert errors(caplog.records, events) == []


@pytest.mark.asyncio
async def test_a_real_error_in_an_event_stream_is_still_logged_and_raised(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app = events_app(monkeypatch, fail=True)
    with capture_logs() as events, pytest.raises((RuntimeError, ExceptionGroup)) as raised:
        await get(app, EVENTS)
    assert 'the stream broke' in repr(raised.value)
    assert errors(caplog.records, events)


def raising(
    content_type: str, error: BaseException, *, reads_disconnect: bool
) -> StreamDisconnectMiddleware:
    """The middleware around an app that starts a response of ``content_type``, maybe reads the client's
    disconnect, and raises ``error``."""

    async def app(_scope: Scope, receive: Receive, send: Send) -> None:
        headers = [(b'content-type', content_type.encode())]
        await send({'type': 'http.response.start', 'status': 200, 'headers': headers})
        if reads_disconnect:
            while (await receive())['type'] != 'http.disconnect':
                pass
        raise error

    return StreamDisconnectMiddleware(app)


async def call(app: ASGIApp) -> None:
    messages = iter([{'type': 'http.disconnect'}])

    async def receive() -> Message:
        return next(messages)

    async def send(_message: Message) -> None:
        return None

    await app({'type': 'http'}, receive, send)


CLOSED = [anyio.BrokenResourceError(), anyio.ClosedResourceError()]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'error',
    [
        anyio.BrokenResourceError(),
        ExceptionGroup('g', CLOSED),
        ExceptionGroup('g', [ExceptionGroup('h', CLOSED)]),
    ],
)
async def test_the_closed_streams_after_a_disconnect_end_the_request_quietly(
    error: Exception,
) -> None:
    with capture_logs() as events:
        await call(raising('text/event-stream; charset=utf-8', error, reads_disconnect=True))
    assert [(e['event'], e['log_level']) for e in events] == [('event_stream_client_left', 'debug')]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('content_type', 'error', 'reads_disconnect'),
    [
        ('text/event-stream', ExceptionGroup('g', [anyio.BrokenResourceError(), KeyError()]), True),
        ('text/event-stream', ExceptionGroup('g', CLOSED), False),
        ('application/json', ExceptionGroup('g', CLOSED), True),
        ('text/event-stream', KeyError(), True),
    ],
)
async def test_anything_else_passes_through(
    content_type: str, error: Exception, reads_disconnect: bool
) -> None:
    with pytest.raises(type(error)) as raised:
        await call(raising(content_type, error, reads_disconnect=reads_disconnect))
    assert raised.value is error
