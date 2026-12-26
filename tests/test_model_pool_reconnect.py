"""A restarted model server is reached again within seconds, not after gRPC's default backoff.

gRPC's reconnect delay grows towards 120 s after repeated failed connects
(https://grpc.github.io/grpc/core/md_doc_connection-backoff.html). The pool's channel
options cap it (``grpc.max_reconnect_backoff_ms``); this runs a real ``grpc.aio`` dummy
server on a Unix domain socket, stops it long enough for the backoff to grow, restarts it on
the same path and times the first successful call. A socket in the test's own directory cannot
be taken by another process while the server is down, as a freed loopback port can
(https://grpc.github.io/grpc/core/md_doc_naming.html, ``unix:path``).
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

import grpc
import pytest
from tritonclient.grpc import service_pb2, service_pb2_grpc

from src.clients.model_pool import GRPC_CHANNEL_OPTIONS, RECONNECT_MAX_BACKOFF_MS, AsyncModelPool


if TYPE_CHECKING:
    from pathlib import Path


class _Live(service_pb2_grpc.GRPCInferenceServiceServicer):
    async def _live(self, request, context):
        return service_pb2.ServerLiveResponse(live=True)

    ServerLive = _live  # the generated RPC name


async def _serve(address: str) -> grpc.aio.Server:
    server = grpc.aio.server()
    service_pb2_grpc.add_GRPCInferenceServiceServicer_to_server(_Live(), server)
    server.add_insecure_port(address)
    await server.start()
    return server


def test_reconnect_backoff_options_are_bounded() -> None:
    options = dict(GRPC_CHANNEL_OPTIONS)
    assert options['grpc.max_reconnect_backoff_ms'] == RECONNECT_MAX_BACKOFF_MS <= 5000
    assert options['grpc.initial_reconnect_backoff_ms'] <= options['grpc.max_reconnect_backoff_ms']
    # the connect timeout of one attempt, not a delay: left at gRPC's default
    # (tests/clients/test_slow_engine_connect.py shows what a short one does)
    assert 'grpc.min_reconnect_backoff_ms' not in options
    # A model server that comes back on a new address (a recreated container) is found within
    # the reconnect bound only if the channel may re-resolve its name that often (gRPC: 30 s).
    assert options['grpc.dns_min_time_between_resolutions_ms'] <= RECONNECT_MAX_BACKOFF_MS
    # channel_args replace tritonclient's defaults, so the ones it sets must stay.
    for key in (
        'grpc.max_send_message_length',
        'grpc.max_receive_message_length',
        'grpc.keepalive_time_ms',
        'grpc.keepalive_timeout_ms',
    ):
        assert key in options


@pytest.mark.asyncio
async def test_pool_reaches_restarted_server_within_bound(tmp_path: Path) -> None:
    address = f'unix:{tmp_path / "m.sock"}'

    async def scenario() -> float:
        server = await _serve(address)
        pool = AsyncModelPool(address, pool_size=1)
        await pool.initialize()
        try:
            assert await pool.health_check()
            await server.stop(None)
            # Long enough for gRPC's default delay to grow past the bound asserted below.
            down_until = time.monotonic() + 28
            while time.monotonic() < down_until:
                assert not await pool.health_check()
                await asyncio.sleep(0.2)
            server = await _serve(address)
            listening = time.monotonic()
            while not await pool.health_check():
                await asyncio.sleep(0.1)
            return time.monotonic() - listening
        finally:
            await pool.close()
            await server.stop(None)

    recovery = await asyncio.wait_for(scenario(), timeout=90)
    # one capped backoff plus scheduling slack on a loaded host; the uncapped default gave 16 s
    assert recovery < RECONNECT_MAX_BACKOFF_MS / 1000 + 5
