"""A fake ``VideoEngine`` gRPC server on a Unix socket: it plays a recorded stream of events, can
abort, stall or refuse, and records what it was asked. The stand-in for the video engine in
the client and job tests. Every wait in it is bounded."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import grpc
from grpc import aio

from src.clients._video_engine_pb import video_engine_v1_pb2 as pb
from src.clients._video_engine_pb.video_engine_v1_pb2_grpc import (
    VideoEngineServicer,
    add_VideoEngineServicer_to_server,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

STALL_CAP_S = 20.0


@dataclass
class Script:
    """What the fake engine does with an ``Analyse`` call."""

    events: Sequence[pb.AnalyseEvent] = ()
    #: Abort with this status after ``abort_after`` events (``None``: never).
    abort_after: int | None = None
    abort_code: grpc.StatusCode = grpc.StatusCode.UNAVAILABLE
    abort_detail: str = 'the engine is draining'
    #: Hang after this many events until the client cancels (``None``: never).
    stall_after: int | None = None
    #: What ``LoadModel`` answers (``loaded``); ``load_abort_code`` aborts it instead when set.
    load_reply: bool = True
    load_abort_code: grpc.StatusCode | None = None
    load_abort_detail: str = 'model_not_loaded'
    load_requests: list[str] = field(default_factory=list)
    status: pb.EngineStatus = field(
        default_factory=lambda: pb.EngineStatus(ready=True, slots_total=16, slots_free=3)
    )
    requests: list[pb.AnalyseRequest] = field(default_factory=list)
    cancel_calls: list[str] = field(default_factory=list)
    #: The call hangs now: a cancel from here on ends the hang and sets ``client_cancelled``. One that lands
    #: while an event is still being sent is raised in the gRPC server, where the script never sees it.
    stalled: asyncio.Event = field(default_factory=asyncio.Event)
    client_cancelled: asyncio.Event = field(default_factory=asyncio.Event)


class _Servicer(VideoEngineServicer):
    def __init__(self, script: Script) -> None:
        self._script = script

    async def Analyse(
        self, request: pb.AnalyseRequest, context: Any
    ) -> AsyncIterator[pb.AnalyseEvent]:
        script = self._script
        script.requests.append(request)
        for sent, event in enumerate(script.events):
            if script.abort_after == sent:
                await context.abort(script.abort_code, script.abort_detail)
            if script.stall_after == sent:
                await self._stall(context)
                return
            yield event
        if script.abort_after is not None and script.abort_after >= len(script.events):
            await context.abort(script.abort_code, script.abort_detail)
        if script.stall_after is not None and script.stall_after >= len(script.events):
            await self._stall(context)

    async def _stall(self, context: Any) -> None:
        self._script.stalled.set()
        try:
            await asyncio.sleep(STALL_CAP_S)
        except asyncio.CancelledError:
            self._script.client_cancelled.set()
            raise
        context.cancelled()

    async def Status(self, request: pb.StatusRequest, context: Any) -> pb.EngineStatus:
        return self._script.status

    async def LoadModel(self, request: pb.LoadModelRequest, context: Any) -> pb.LoadModelReply:
        self._script.load_requests.append(request.name)
        if self._script.load_abort_code is not None:
            await context.abort(self._script.load_abort_code, self._script.load_abort_detail)
        return pb.LoadModelReply(loaded=self._script.load_reply)

    async def Cancel(self, request: pb.CancelRequest, context: Any) -> pb.CancelReply:
        self._script.cancel_calls.append(request.video_ref)
        if request.video_ref == 'unknown':
            await context.abort(grpc.StatusCode.NOT_FOUND, 'no video unknown')
        return pb.CancelReply()


@asynccontextmanager
async def serving(
    script: Script, socket: Path, interceptors: Sequence[aio.ServerInterceptor] = ()
) -> AsyncIterator[str]:
    """The address (``unix:<path>``) of a fake engine playing ``script`` for the block's duration."""
    server = aio.server(interceptors=list(interceptors))
    add_VideoEngineServicer_to_server(_Servicer(script), server)
    address = f'unix:{socket}'
    server.add_insecure_port(address)
    await server.start()
    try:
        yield address
    finally:
        await server.stop(grace=1.0)


def still(t_s: float, jpeg: bytes = b'\xff\xd8jpeg\xff\xd9', **boxes: Any) -> pb.AnalyseEvent:
    return pb.AnalyseEvent(still=pb.Still(t_s=t_s, jpeg=jpeg, width=640, height=360, **boxes))


def window_end(
    no: int, start_s: float, end_s: float, *, done: bool = False, **fields: Any
) -> pb.AnalyseEvent:
    return pb.AnalyseEvent(
        window_end=pb.WindowEnd(window_no=no, start_s=start_s, end_s=end_s, done=done, **fields)
    )


def refusal(code: pb.RefusalCode.ValueType, detail: str = '') -> pb.AnalyseEvent:
    return pb.AnalyseEvent(refusal=pb.Refusal(code=code, detail=detail))
