"""The engine's door for the sign-in tests: interceptors on a real gRPC server that refuse a call
without the three entries, as layer 1 does (``37_shared_service_phase0_cards.md``, B4):
``UNAUTHENTICATED`` for a missing or wrong secret or name, ``ServerLive`` alone open.
"""

from __future__ import annotations

from concurrent import futures
from typing import Any, override

import grpc
from clients._engine_server import Engine
from grpc import aio
from tritonclient.grpc import service_pb2, service_pb2_grpc


SECRET = 'a-test-secret-of-at-least-32-bytes'
CLASSES = ('live', 'interactive', 'bulk', 'backfill')


class Door:
    """What the door saw: ``admitted`` as ``(method, class)``, ``refused`` as method names."""

    def __init__(self, secret: str = SECRET, code: grpc.StatusCode | None = None) -> None:
        self.secret = secret
        #: refuse every signed call too, with this status
        self.code = code
        self.admitted: list[tuple[str, str]] = []
        self.refused: list[str] = []

    def admits(self, method: str, metadata: Any) -> bool:
        entries = dict(metadata or ())
        ok = (
            self.code is None
            and entries.get('authorization') == f'Bearer {self.secret}'
            and entries.get('op-client') == 'openprocessor'
            and entries.get('op-queue-class') in CLASSES
        )
        if ok:
            self.admitted.append((method, entries['op-queue-class']))
        else:
            self.refused.append(method)
        return ok

    def classes(self, method: str) -> set[str]:
        return {queue_class for name, queue_class in self.admitted if name == method}


class _Interceptor(grpc.ServerInterceptor):
    def __init__(self, door: Door) -> None:
        self.door = door

    @override
    def intercept_service(self, continuation: Any, handler_call_details: Any) -> Any:
        method = handler_call_details.method.rsplit('/', 1)[1]
        if method == 'ServerLive' or self.door.admits(
            method, handler_call_details.invocation_metadata
        ):
            return continuation(handler_call_details)

        def refuse(_request: Any, context: Any) -> None:
            context.abort(self.door.code or grpc.StatusCode.UNAUTHENTICATED, 'CREDENTIALS_REFUSED')

        return grpc.unary_unary_rpc_method_handler(refuse)


class AsyncInterceptor(aio.ServerInterceptor):
    """The door on an ``aio`` server (the fake video engine)."""

    def __init__(self, door: Door) -> None:
        self.door = door

    @override
    async def intercept_service(self, continuation: Any, handler_call_details: Any) -> Any:
        method = handler_call_details.method.rsplit('/', 1)[1]
        handler = await continuation(handler_call_details)
        if self.door.admits(method, handler_call_details.invocation_metadata):
            return handler

        async def refuse(_request: Any, context: Any) -> None:
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, 'CREDENTIALS_REFUSED')

        async def refuse_stream(request: Any, context: Any) -> Any:
            await refuse(request, context)
            yield  # pragma: no cover - abort raises

        if handler.response_streaming:
            return grpc.unary_stream_rpc_method_handler(refuse_stream)
        return grpc.unary_unary_rpc_method_handler(refuse)


class _LiveEngine(Engine):
    @override
    def ServerLive(self, request: Any, context: Any) -> Any:
        return service_pb2.ServerLiveResponse(live=True)


class DoorServer:
    """``clients._engine_server.Engine`` behind a :class:`Door`, on a loopback port."""

    def __init__(self, door: Door, models: dict[str, str]) -> None:
        self.door = door
        self.engine = _LiveEngine(models)
        self.server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=8), interceptors=[_Interceptor(door)]
        )
        service_pb2_grpc.add_GRPCInferenceServiceServicer_to_server(self.engine, self.server)
        self.url = f'127.0.0.1:{self.server.add_insecure_port("127.0.0.1:0")}'
        self.server.start()

    def stop(self) -> None:
        self.server.stop(grace=0).wait(5)
