"""An engine that is slow to take up a connection is not an engine that is down.

``grpc.min_reconnect_backoff_ms`` is not a delay between attempts: it is gRPC's
``MIN_CONNECT_TIMEOUT``, the time one connection attempt is given to complete (default 20 s;
https://github.com/grpc/grpc/blob/master/doc/connection-backoff.md, and the argument's entry in
``grpc/impl/channel_arg_names.h``). Set to 250 it cut every first attempt off at about 0.3 s,
whatever the call's own deadline, and the call failed ``UNAVAILABLE``.

A proxy in front of a real gRPC server takes up each connection only after
:data:`TAKE_UP_AFTER_S`, several times that limit and far under any call deadline used here, so
each test turns on whether the answer comes, never on how long it took. Every channel sets the
attempt's time to one constant, ``CONNECT_TIMEOUT_MS``, the Rust client's dial timeout.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import grpc
import pytest
from clients._engine_server import YOLO, Running

from src.clients import engine_control
from src.clients.frame_engine import ENGINE_CHANNEL_OPTIONS
from src.clients.model_pool import GRPC_CHANNEL_OPTIONS
from src.clients.video_engine import CHANNEL_OPTIONS as VIDEO_CHANNEL_OPTIONS
from src.config.frame_engine import CONNECT_TIMEOUT_MS


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

TAKE_UP_AFTER_S = 1.5
CALL_DEADLINE_S = 30.0
CHANNELS = pytest.mark.parametrize(
    'options',
    [ENGINE_CHANNEL_OPTIONS, GRPC_CHANNEL_OPTIONS, VIDEO_CHANNEL_OPTIONS],
    ids=['frame engine', 'model server', 'video engine'],
)
RUST_SETTINGS = (
    Path(__file__).resolve().parents[2] / 'engine/crates/op_engine_client/src/settings.rs'
)


async def _pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    with contextlib.suppress(OSError):
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    writer.close()


@asynccontextmanager
async def _slow_to_accept(port: int) -> AsyncIterator[str]:
    """The address of a proxy to ``127.0.0.1:port`` that leaves a new connection unanswered for
    :data:`TAKE_UP_AFTER_S`."""
    connections: set[asyncio.Task[None]] = set()

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        connections.add(task)
        await asyncio.sleep(TAKE_UP_AFTER_S)
        upstream_reader, upstream_writer = await asyncio.open_connection('127.0.0.1', port)
        async with asyncio.TaskGroup() as pumps:
            pumps.create_task(_pump(reader, upstream_writer))
            pumps.create_task(_pump(upstream_reader, writer))

    server = await asyncio.start_server(handle, '127.0.0.1', 0)
    try:
        yield f'127.0.0.1:{server.sockets[0].getsockname()[1]}'
    finally:
        server.close()
        for task in connections:
            task.cancel()
        await asyncio.gather(*connections, return_exceptions=True)


@CHANNELS
def test_every_channel_gives_an_attempt_the_one_connect_timeout(
    options: tuple[tuple[str, int], ...] | list[tuple[str, int]],
) -> None:
    assert dict(options)['grpc.min_reconnect_backoff_ms'] == CONNECT_TIMEOUT_MS >= 1000


def test_the_connect_timeout_is_the_rust_clients_dial_timeout() -> None:
    found = re.search(
        r'pub const CONNECT_TIMEOUT: Duration = Duration::from_secs\((\d+)\);',
        RUST_SETTINGS.read_text(),
    )

    assert found is not None
    assert int(found[1]) * 1000 == CONNECT_TIMEOUT_MS


@CHANNELS
@pytest.mark.asyncio
async def test_a_call_waits_for_a_connection_for_as_long_as_its_own_deadline_allows(
    engine: Running, options: tuple[tuple[str, int], ...] | list[tuple[str, int]]
) -> None:
    async with (
        _slow_to_accept(engine.port) as target,
        grpc.aio.insecure_channel(target, options=list(options)) as channel,
    ):
        index = channel.unary_unary('/inference.GRPCInferenceService/RepositoryIndex')
        await index(b'', timeout=CALL_DEADLINE_S)

    assert ('index', '') in engine.engine.calls


@pytest.mark.asyncio
async def test_a_control_read_gets_its_answer_from_an_engine_that_is_slow_to_accept(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    # every control call opens a channel of its own, so every one of them connects afresh
    monkeypatch.setattr(engine_control, 'READ_TIMEOUT_S', CALL_DEADLINE_S)

    async with _slow_to_accept(engine.port) as target:
        rows = await engine_control.EngineControl(target).index()

    assert YOLO in {row['name'] for row in rows}
