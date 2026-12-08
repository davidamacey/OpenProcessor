"""What the API's client repeats when the transport fails, against the engine's stub pipeline.

gRPC status-code guide (https://grpc.io/docs/guides/status-codes/): INTERNAL is "reserved for
serious errors"; UNAVAILABLE is transient and "not always safe to retry non-idempotent
operations". The engine call is a pure function of the photo and the plan, so repeating it is
safe; an INTERNAL the *engine* raised for the photo would fail again (that case is
``test_native_front_contract.py``, word ``internal``). The two are told apart by the details: the
engine's start with ``wire.ENGINE_ERROR_PREFIX``.

A real reset of a stream cannot be made on demand, so a small relay sits between the client and
the engine binary: it ends the first calls the way a reset stream does (the status text the
transport gave in the 2026-11-13 chain) and passes every later call to the engine.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, override

import grpc
import pytest
import pytest_asyncio
from tritonclient.grpc import service_pb2_grpc

from src.clients import frame_engine
from src.clients.triton_pool_core import AsyncTritonPool
from src.domain import frame_engine_wire as wire

from .engines import PHOTO


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from .conftest import StartEngine
    from .engines import RustEngine

pytestmark = [pytest.mark.native, pytest.mark.asyncio(loop_scope='function')]

PLAN = wire.EnginePlan(branches=('embed_frame',), embed=wire.EmbedSpec('pe', 336), crops='none')
TRANSPORT_TEXTS = (
    'Stream removed',
    'Received RST_STREAM with error code 1',
    'frame of size 9 overflows local window of 4',
)


class _Relay(service_pb2_grpc.GRPCInferenceServiceServicer):
    """Ends the first ``infer_losses`` ModelInfer calls with an INTERNAL the engine did not raise
    and the first ``ready_refusals`` ModelReady calls with UNAVAILABLE; passes the rest on."""

    def __init__(
        self, engine: RustEngine, *, infer_losses: int = 0, text: str = '', ready_refusals: int = 0
    ) -> None:
        self.upstream = engine.stub()
        self.infer_losses, self.text, self.ready_refusals = infer_losses, text, ready_refusals
        self.infers = 0
        self.ready_asked = 0

    @override
    async def ModelInfer(self, request: Any, context: Any) -> Any:
        self.infers += 1
        if self.infers <= self.infer_losses:
            await context.abort(grpc.StatusCode.INTERNAL, self.text)
        return await self.upstream.ModelInfer(request)

    @override
    async def ModelReady(self, request: Any, context: Any) -> Any:
        self.ready_asked += 1
        if self.ready_asked <= self.ready_refusals:
            await context.abort(grpc.StatusCode.UNAVAILABLE, 'Too many pings')
        return await self.upstream.ModelReady(request)


@pytest_asyncio.fixture
async def relay_pool() -> AsyncIterator[Any]:
    """``await relay_pool(relay)``: the API's pool on a server that serves ``relay``."""
    servers: list[Any] = []
    pools: list[AsyncTritonPool] = []

    async def open_(relay: _Relay) -> AsyncTritonPool:
        server = grpc.aio.server()
        service_pb2_grpc.add_GRPCInferenceServiceServicer_to_server(relay, server)
        port = server.add_insecure_port('127.0.0.1:0')
        await server.start()
        servers.append(server)
        pool = AsyncTritonPool(url=f'127.0.0.1:{port}', pool_size=3, max_concurrent=4)
        await pool.initialize()
        pools.append(pool)
        return pool

    yield open_
    for pool in pools:
        await pool.close()
    for server in servers:
        await server.stop(0)


@pytest_asyncio.fixture
async def no_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    async def instant(_s: float) -> None:
        return None

    monkeypatch.setattr(frame_engine, 'RETRY_SLEEP', instant)


@pytest.mark.usefixtures('no_wait')
@pytest.mark.parametrize('text', TRANSPORT_TEXTS)
async def test_a_call_lost_with_its_stream_is_sent_again(
    start: StartEngine, relay_pool: Any, text: str
) -> None:
    relay = _Relay(await start(), infer_losses=2, text=text)
    answer = await frame_engine.process(await relay_pool(relay), PHOTO, PLAN)
    assert answer.status == wire.STATUS_OK
    assert relay.infers == 3


@pytest.mark.usefixtures('no_wait')
async def test_a_stream_lost_every_time_ends_after_the_bounded_retries(
    start: StartEngine, relay_pool: Any
) -> None:
    relay = _Relay(await start(), infer_losses=99, text='Stream removed')
    with pytest.raises(frame_engine.EngineCallError):
        await frame_engine.process(await relay_pool(relay), PHOTO, PLAN)
    assert relay.infers == 1 + frame_engine.RETRIES


@pytest.mark.usefixtures('no_wait')
async def test_a_refused_probe_succeeds_on_the_next_channel(
    start: StartEngine, relay_pool: Any
) -> None:
    relay = _Relay(await start(), ready_refusals=1)
    readiness = await frame_engine.probe_ready(await relay_pool(relay))
    assert (readiness.outcome, readiness.attempts) == (frame_engine.PROBE_RECOVERED, 2)
    assert readiness.ready


@pytest.mark.usefixtures('no_wait')
async def test_a_probe_refused_every_time_is_undelivered_not_not_ready(
    start: StartEngine, relay_pool: Any
) -> None:
    relay = _Relay(await start(), ready_refusals=99)
    readiness = await frame_engine.probe_ready(await relay_pool(relay))
    assert readiness.outcome == frame_engine.PROBE_UNDELIVERED
    assert readiness.attempts == frame_engine.PROBE_ATTEMPTS == relay.ready_asked
    assert readiness.code == 'StatusCode.UNAVAILABLE'
    assert not readiness.ready


@pytest.mark.usefixtures('no_wait')
async def test_an_answer_of_not_ready_is_not_retried(start: StartEngine, relay_pool: Any) -> None:
    engine = await start()
    await engine.set_ready(False)
    relay = _Relay(engine)
    readiness = await frame_engine.probe_ready(await relay_pool(relay))
    assert (readiness.outcome, readiness.attempts) == (frame_engine.PROBE_NOT_READY, 1)
    assert relay.ready_asked == 1


@pytest.mark.usefixtures('no_wait')
async def test_the_ingest_gate_does_not_answer_503_for_one_refused_probe(
    start: StartEngine, relay_pool: Any, tmp_path: Any
) -> None:
    """The 2026-11-13 chain: the probe met a GOAWAY and the whole request was refused."""
    from curation.engine_fakes import engine_service

    from src.services.curation import ingest_gpu_decode

    ingest_gpu_decode._READY.clear()
    svc, *_ = engine_service(tmp_path)
    svc.frame_engine = await relay_pool(_Relay(await start(), ready_refusals=1))
    try:
        assert await ingest_gpu_decode.engine_ready(svc) is True
    finally:
        ingest_gpu_decode._READY.clear()
