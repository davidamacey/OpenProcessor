"""The analysis worker's client of the video engine (``engine/video_engine/``, contract
``engine/video_engine/proto/video_engine_v1.proto``, stubs in ``src/clients/_video_engine_pb/``).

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
(transient, not a failed attempt), it still holds an earlier call for the video (cancel it, ask again), a window did not arrive in time (transient), the
detector the request names is not loaded in that engine (transient: ``load_model`` loads it), the engine
refused the task statement or its model (:class:`VideoEngineTasksRejectedError`) or the request itself (final). A video the engine refuses is not an error: it arrives as a
``Refusal`` event.

Engines differ in what they run (``EngineStatus.tasks_version``): the Rust engine takes each request's own tasks
(version 2) and refuses a request that does not state them; the C++ engine answers 0 and runs one fixed set, so it
is sent no statement.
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
from src.config.engine_client import engine_headers, report_refused_sign_in
from src.config.frame_engine import CONNECT_TIMEOUT_MS
from src.config.video_engine import video_object_model


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

MIB = 1024 * 1024
#: The engine's own message bound: a still of up to 8 MiB (it skips a larger one) plus its boxes.
MAX_MESSAGE_BYTES = 16 * MIB
STATUS_TIMEOUT_S = 3.0
CANCEL_TIMEOUT_S = 5.0
#: A model load captures graphs for seconds on a busy card.
LOAD_TIMEOUT_S = 120.0
#: The task statement this client writes (``AnalyseRequest.tasks_version``); an engine runs it when its
#: ``EngineStatus.tasks_version`` is at least this.
TASKS_VERSION = 2
CHANNEL_OPTIONS: tuple[tuple[str, int], ...] = (
    ('grpc.keepalive_time_ms', 30_000),
    ('grpc.keepalive_timeout_ms', 10_000),
    ('grpc.keepalive_permit_without_calls', 1),
    ('grpc.http2.max_pings_without_data', 0),
    ('grpc.max_send_message_length', MAX_MESSAGE_BYTES),
    ('grpc.max_receive_message_length', MAX_MESSAGE_BYTES),
    ('grpc.initial_reconnect_backoff_ms', 250),
    # the time one connection attempt gets, not a delay: see CONNECT_TIMEOUT_MS
    ('grpc.min_reconnect_backoff_ms', CONNECT_TIMEOUT_MS),
    ('grpc.max_reconnect_backoff_ms', 3000),
)
_NOT_LOADED = 'model_not_loaded'
#: The first words of the engine's answers to a request whose task statement it refuses
#: (``engine/crates/frame_engine/src/video/service``).
_TASKS_REFUSED = (
    'the request does not state its tasks',
    'object_model_missing',
    'object_model_without_objects',
    'object_model_not_detect',
    'object_model_unreadable',
    'crop_encoder_unreadable',
    'crop_encoder_without_objects',
    'too_many_detectors',
)
#: The refusals of a model whose manifest the engine cannot read (the detector, the library's crop encoder): the
#: video's reason is the model, not the tasks.
MODEL_UNREADABLE = ('object_model_unreadable', 'crop_encoder_unreadable')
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


class VideoEngineModelNotLoadedError(VideoEngineError):
    """A model the request needs is not loaded in the engine (``FAILED_PRECONDITION``,
    ``model_not_loaded: <name>``); an idle unload can take it between ``Status`` and the call. ``model`` is the
    name the engine gives, ``None`` when it gives none. Load it and ask again."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.model: str | None = detail.partition(':')[2].strip() or None


class VideoEngineRejectedError(VideoEngineError):
    """The engine refused the request itself (a bad path, rotation or time): retrying cannot help."""

    transient = False


class VideoEngineSignInRefusedError(VideoEngineRejectedError):
    """The engine refused who is calling, not what is asked: a wrong or missing secret, or a method, class or
    folder this client may not use. Nothing is known of the video."""


class VideoEngineTasksRejectedError(VideoEngineRejectedError):
    """The engine refused the task statement of the request or the model it names: no task statement
    (``tasks_version``), an object model that is missing, not a detector, or one detector too many. The video is
    refused with that reason and opened again when the choice or the engine changes."""


@dataclass(frozen=True)
class ReplicaStatus:
    """One engine's answer to ``Status``; ``status`` is ``None`` when it did not answer."""

    url: str
    status: pb.EngineStatus | None
    reason: str = ''
    refused: bool = False
    """The engine refused this client's sign-in: it is up, and asking again gets the same answer."""

    @property
    def unloaded(self) -> list[str]:
        """The models a not-ready engine says it only has to have loaded (``model <name> is not loaded``); an
        engine of a fixed task set, a draining one and one whose load failed have none."""
        status = self.status
        if (
            status is None
            or status.ready
            or status.tasks_version < TASKS_VERSION
            or not status.not_ready_reason.endswith(' is not loaded')
        ):
            return []
        return [m.name for m in status.models if not m.engine_built]

    @property
    def usable(self) -> bool:
        """Takes a video: ready, or ready once its unloaded models are loaded."""
        return self.status is not None and (self.status.ready or bool(self.unloaded))

    def runs_tasks(self, *, stated: bool) -> bool:
        """Whether this ready engine runs a set of tasks: one that takes a task statement runs any; one that runs a
        fixed set runs only a choice that is that set (``stated`` false)."""
        return self.usable and (not stated or self.tasks_version >= TASKS_VERSION)

    @property
    def tasks_version(self) -> int:
        """The task statement version the engine runs; 0 for one that did not answer or runs a fixed set."""
        return self.status.tasks_version if self.status is not None else 0


def engine_fingerprint(statuses: Sequence[ReplicaStatus]) -> str:
    """What the ready engines can run, as one string: each ready engine's address and ``tasks_version``. A refusal of
    a video's tasks is made under this, so it is tried again only when an engine that runs them appears."""
    return ';'.join(sorted(f'{s.url}={s.tasks_version}' for s in statuses if s.usable))


class EngineApi(Protocol):
    """What the analysis job and the dispatcher use of the engines (the fake in tests has the same shape)."""

    async def statuses(self) -> list[ReplicaStatus]: ...

    def analyse(
        self, url: str, request: pb.AnalyseRequest, *, event_wait_s: float
    ) -> AsyncGenerator[pb.AnalyseEvent, None]: ...

    async def load_model(self, url: str, name: str) -> bool: ...

    async def cancel(self, url: str, video_ref: str) -> None: ...

    async def close(self) -> None: ...


def state_default_tasks(request: pb.AnalyseRequest) -> None:
    """Writes today's tasks into ``request``: the object detector the deployment names, run on the video
    (``want_faces`` is the caller's). An engine of ``tasks_version`` 2 runs only what a request states. The
    analysis job states its own tasks; this is for a caller that runs the default (the benchmark client)."""
    request.MergeFrom(
        pb.AnalyseRequest(
            tasks_version=TASKS_VERSION, run_objects=True, object_model=video_object_model()
        )
    )


def _refused_sign_in(code: grpc.StatusCode) -> bool:
    """Whether the engine refused who is calling; logged once. Such a call is never made again."""
    if code not in (grpc.StatusCode.UNAUTHENTICATED, grpc.StatusCode.PERMISSION_DENIED):
        return False
    report_refused_sign_in(str(code))
    return True


def _metadata() -> tuple[tuple[str, str], ...]:
    """The sign-in entries of one call, as a stub takes them."""
    return tuple(engine_headers().items())


def _translate(error: aio.AioRpcError) -> VideoEngineError:
    code, detail = error.code(), error.details() or ''
    if _refused_sign_in(code):
        return VideoEngineSignInRefusedError(f'the video engine refused this client: {detail}')
    if code == grpc.StatusCode.RESOURCE_EXHAUSTED:
        return VideoEngineBusyError(detail)
    if code == grpc.StatusCode.ALREADY_EXISTS:
        return VideoEngineAlreadyRunningError(detail)
    if code == grpc.StatusCode.FAILED_PRECONDITION and detail.startswith(_NOT_LOADED):
        return VideoEngineModelNotLoadedError(detail)
    if code in (grpc.StatusCode.INVALID_ARGUMENT, grpc.StatusCode.FAILED_PRECONDITION):
        if detail.startswith(_TASKS_REFUSED):
            return VideoEngineTasksRejectedError(detail)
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
            reply = await self._stubs[url].Status(
                pb.StatusRequest(), timeout=STATUS_TIMEOUT_S, metadata=_metadata()
            )
        except aio.AioRpcError as error:
            refused = _refused_sign_in(error.code())
            return ReplicaStatus(url, None, error.details() or error.code().name, refused)
        return ReplicaStatus(url, reply, reply.not_ready_reason)

    async def analyse(
        self, url: str, request: pb.AnalyseRequest, *, event_wait_s: float
    ) -> AsyncGenerator[pb.AnalyseEvent, None]:
        """The events of one video in media order. Close it (``contextlib.aclosing``) to cancel.

        Raises:
            VideoEngineUnavailableError, VideoEngineBusyError, VideoEngineRejectedError: the call failed (see the module text).
            VideoEngineTimeoutError: no event came within ``event_wait_s``.
        """
        call = self._stubs[url].Analyse(request, metadata=_metadata())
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

    async def load_model(self, url: str, name: str) -> bool:
        """Ask the engine to load the detect model ``name`` for later requests; whether this call loaded it
        (``False``: it already was). Only an engine of ``tasks_version`` 2 has the call.

        Raises:
            VideoEngineRejectedError: not a detect model, or past the engine's bound of detectors.
            VideoEngineUnavailableError: the engine is down, draining or does not answer.
        """
        try:
            reply = await self._stubs[url].LoadModel(
                pb.LoadModelRequest(name=name), timeout=LOAD_TIMEOUT_S, metadata=_metadata()
            )
        except aio.AioRpcError as error:
            raise _translate(error) from None
        return bool(reply.loaded)

    async def cancel(self, url: str, video_ref: str) -> None:
        """Ask the engine to stop a video's call. An unknown video (finished) and an engine that
        does not answer are not errors: the stream's own end frees the slot."""
        try:
            await self._stubs[url].Cancel(
                pb.CancelRequest(video_ref=video_ref),
                timeout=CANCEL_TIMEOUT_S,
                metadata=_metadata(),
            )
        except aio.AioRpcError as error:
            if error.code() not in (grpc.StatusCode.NOT_FOUND, grpc.StatusCode.UNAVAILABLE):
                raise _translate(error) from None

    async def close(self) -> None:
        for channel in self._channels.values():
            await channel.close(grace=None)
