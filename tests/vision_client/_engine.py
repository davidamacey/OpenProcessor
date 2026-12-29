"""An in-process ``VisionService`` that records what arrives with each call."""

from __future__ import annotations

import secrets
from concurrent import futures
from typing import TYPE_CHECKING, Any, Self, cast

import grpc
from openprocessor_vision import pb
from openprocessor_vision._pb import vision_pb2_grpc


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


#: Made for this run: no secret, real or made up, is written in the tree.
SECRET = secrets.token_urlsafe(32)


def secret_file(folder: Path, secret: str = SECRET) -> Path:
    path = folder / 'secret'
    path.write_text(f'{secret}\n', encoding='ascii')
    path.chmod(0o600)
    return path


def recording_engine() -> Engine:
    """An :class:`Engine`. The generated base answers UNIMPLEMENTED for the methods it leaves out,
    which the base's typed stub calls abstract."""
    return cast('type[Any]', Engine)()


class Engine(vision_pb2_grpc.VisionServiceServicer):
    """``Detect`` and ``AnalyzeVideo``. ``calls`` holds each call's metadata and seconds left."""

    def __init__(self) -> None:
        self.calls: list[tuple[dict[str, str | bytes], float]] = []
        #: ``(status code, trailing metadata)`` to refuse the next calls with.
        self.refusal: tuple[grpc.StatusCode, tuple[tuple[str, bytes], ...]] | None = None
        self.reply = pb.DetectResponse(
            result=pb.DetectResult(detections=[pb.Detection(class_name='car', score=0.5)])
        )
        self.address = ''
        self._server: grpc.Server | None = None

    def _note(self, context: grpc.ServicerContext) -> None:
        # The first of two entries counts, as the engine reads a header (``HeaderMap::get``).
        metadata = dict(reversed(tuple(context.invocation_metadata())))
        self.calls.append((metadata, context.time_remaining()))
        if self.refusal is not None:
            code, trailing = self.refusal
            context.set_trailing_metadata(trailing)
            context.abort(code, 'refused')

    def Detect(self, request: pb.DetectRequest, context: Any) -> pb.DetectResponse:
        self._note(context)
        return self.reply

    def AnalyzeVideo(
        self, request_iterator: Any, context: Any
    ) -> Iterator[pb.AnalyzeVideoResponse]:
        self._note(context)
        for _ in request_iterator:
            pass
        yield pb.AnalyzeVideoResponse(done=pb.VideoDone(frames_answered_count=1))

    def start(self, credentials: grpc.ServerCredentials | None = None) -> Self:
        room = 64 * 1024 * 1024
        server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=4),
            options=[('grpc.max_receive_message_length', room)],
        )
        vision_pb2_grpc.add_VisionServiceServicer_to_server(self, server)
        if credentials is None:
            port = server.add_insecure_port('127.0.0.1:0')
        else:
            port = server.add_secure_port('127.0.0.1:0', credentials)
        server.start()
        self._server = server
        self.address = f'127.0.0.1:{port}'
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.stop(grace=None).wait()
