"""The analysis worker's client of the video engine (``native/video_engine/``, contract
``native/video_engine/proto/video_engine_v1.proto``, stubs in ``src/clients/_video_engine_pb/``).

One channel per engine address (``OP_VIDEO_ENGINE_URLS``). ``Status`` is a unary call with a deadline;
``Analyse`` is a server-streaming call read one event at a time (grpc.aio's ``UnaryStreamCall.read``,
https://grpc.github.io/grpc/python/grpc_asyncio.html), each read bounded by the caller's wait so a
window that never arrives ends the call instead of holding a worker; a stream that ends early is
cancelled on the way out (``call.cancel()``) so the engine frees the slot. gRPC deadlines cover a
whole call, and a video's call lasts as long as the video does, so the per-event wait is the bound.
Keepalive is the gRPC guide's (https://grpc.io/docs/guides/keepalive/), inside what the engine's
server accepts (its pings every 30 s, clients' pings no closer than 20 s).

What goes wrong is a small closed set (:class:`VideoEngineError` and its subclasses): the engine is
unavailable or draining (transient; a drain says where to resume), its waiting line is full
(transient, not a failed attempt), it still holds an earlier call for the video (cancel it, ask again), a window did not arrive in time (transient), or the engine
refused the request itself (final). A video the engine refuses is not an error: it arrives as a
``Refusal`` event.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import grpc
from grpc import aio

from src.clients._video_engine_pb import video_engine_v1_pb2 as pb
from src.clients._video_engine_pb.video_engine_v1_pb2_grpc import VideoEngineStub


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

MIB = 1024 * 1024
#: The engine's own message bound: a still of up to 8 MiB (it skips a larger one) plus its boxes.
MAX_MESSAGE_BYTES = 16 * MIB
STATUS_TIMEOUT_S = 3.0
CANCEL_TIMEOUT_S = 5.0
CHANNEL_OPTIONS: tuple[tuple[str, int], ...] = (
    ('grpc.keepalive_time_ms', 30_000),
    ('grpc.keepalive_timeout_ms', 10_000),
    ('grpc.keepalive_permit_without_calls', 1),
    ('grpc.http2.max_pings_without_data', 0),
    ('grpc.max_send_message_length', MAX_MESSAGE_BYTES),
    ('grpc.max_receive_message_length', MAX_MESSAGE_BYTES),
    ('grpc.initial_reconnect_backoff_ms', 250),
    ('grpc.min_reconnect_backoff_ms', 250),
    ('grpc.max_reconnect_backoff_ms', 3000),
)
_RESUME_AT = re.compile(r'resume at ([0-9]+(?:\.[0-9]+)?) s')


class VideoEngineError(Exception):
    """The call to an engine did not give an answer; ``transient`` says whether a later try can."""

    transient = True


class VideoEngineUnavailableError(VideoEngineError):
    """The engine is down, draining or has no free slot. ``resume_at_s`` is where a draining engine
    says the next call should start (its ``resume at T s``), else ``None``."""

    def __init__(self, detail: str, resume_at_s: float | None = None) -> None:
        super().__init__(detail)
        self.resume_at_s = resume_at_s


class VideoEngineAlreadyRunningError(VideoEngineError):
    """The engine still holds a call for this video (``ALREADY_EXISTS``): one an earlier attempt left behind, as
    the caller owns the video's one analysis. Cancel it and ask again; not a failed attempt."""


class VideoEngineBusyError(VideoEngineError):
    """The engine's waiting line is full (``RESOURCE_EXHAUSTED``): wait, do not count a failure."""


class VideoEngineTimeoutError(VideoEngineError):
    """No event arrived within the caller's wait bound; the call was cancelled."""


class VideoEngineRejectedError(VideoEngineError):
    """The engine refused the request itself (a bad path, rotation or time): retrying cannot help."""

    transient = False


@dataclass(frozen=True)
class ReplicaStatus:
    """One engine's answer to ``Status``; ``status`` is ``None`` when it did not answer."""

    url: str
    status: pb.EngineStatus | None
    reason: str = ''

    @property
    def usable(self) -> bool:
        return self.status is not None and self.status.ready


class EngineApi(Protocol):
    """What the analysis job and the dispatcher use of the engines (the fake in tests has the same shape)."""

    async def statuses(self) -> list[ReplicaStatus]: ...

    def analyse(
        self, url: str, request: pb.AnalyseRequest, *, event_wait_s: float
    ) -> AsyncGenerator[pb.AnalyseEvent, None]: ...

    async def cancel(self, url: str, video_ref: str) -> None: ...

    async def close(self) -> None: ...


def _translate(error: aio.AioRpcError) -> VideoEngineError:
    code, detail = error.code(), error.details() or ''
    if code == grpc.StatusCode.RESOURCE_EXHAUSTED:
        return VideoEngineBusyError(detail)
    if code == grpc.StatusCode.ALREADY_EXISTS:
        return VideoEngineAlreadyRunningError(detail)
    if code in (grpc.StatusCode.INVALID_ARGUMENT, grpc.StatusCode.FAILED_PRECONDITION):
        return VideoEngineRejectedError(detail)
    resume = _RESUME_AT.search(detail)
    return VideoEngineUnavailableError(
        detail or code.name, float(resume.group(1)) if resume else None
    )


class VideoEngineClient:
    """Channels to the engines of one run; create it inside the running event loop and ``close`` it."""

    def __init__(self, urls: tuple[str, ...]) -> None:
        self._channels = {url: aio.insecure_channel(url, options=CHANNEL_OPTIONS) for url in urls}
        self._stubs = {url: VideoEngineStub(channel) for url, channel in self._channels.items()}

    async def statuses(self) -> list[ReplicaStatus]:
        """Every engine's ``Status`` in address order; one that does not answer in time is listed
        with no status and its reason."""
        return [await self._status(url) for url in self._stubs]

    async def _status(self, url: str) -> ReplicaStatus:
        try:
            reply = await self._stubs[url].Status(pb.StatusRequest(), timeout=STATUS_TIMEOUT_S)
        except aio.AioRpcError as error:
            return ReplicaStatus(url, None, error.details() or error.code().name)
        return ReplicaStatus(url, reply, reply.not_ready_reason)

    async def analyse(
        self, url: str, request: pb.AnalyseRequest, *, event_wait_s: float
    ) -> AsyncGenerator[pb.AnalyseEvent, None]:
        """The events of one video in media order. Close it (``contextlib.aclosing``) to cancel.

        Raises:
            VideoEngineUnavailableError, VideoEngineBusyError, VideoEngineRejectedError: the call failed (see the module text).
            VideoEngineTimeoutError: no event came within ``event_wait_s``.
        """
        call = self._stubs[url].Analyse(request)
        try:
            while True:
                try:
                    async with asyncio.timeout(event_wait_s):
                        event = await call.read()
                except TimeoutError:
                    raise VideoEngineTimeoutError(
                        f'no event from {url} within {event_wait_s:.0f} s'
                    ) from None
                except aio.AioRpcError as error:
                    raise _translate(error) from None
                if event is aio.EOF:
                    return
                yield event
        finally:
            call.cancel()

    async def cancel(self, url: str, video_ref: str) -> None:
        """Ask the engine to stop a video's call. An unknown video (finished) and an engine that
        does not answer are not errors: the stream's own end frees the slot."""
        try:
            await self._stubs[url].Cancel(
                pb.CancelRequest(video_ref=video_ref), timeout=CANCEL_TIMEOUT_S
            )
        except aio.AioRpcError as error:
            if error.code() not in (grpc.StatusCode.NOT_FOUND, grpc.StatusCode.UNAVAILABLE):
                raise _translate(error) from None

    async def close(self) -> None:
        for channel in self._channels.values():
            await channel.close(grace=None)
