"""``op.periodic.serving_inventory`` reads the single default server when no serving profile is active.

With no profile the deployment serves from the frame engine (docs/ARCHITECTURE.md, "Serving profile and the
model router"); an inventory that read nothing left ``serving_reports`` empty, so the capability document said
every model was unbuilt on a default install (ch18 gate B1). Offline: the database writes are recorded by a fake
session, the engine's index is a fake ``EngineControl`` and the metrics are an ``httpx.MockTransport``.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from src.clients.model_router import DEFAULT_SERVER
from src.services.periodic import serving_inventory


INDEX = [
    {'name': 'identity_text_detector', 'version': '1', 'state': 'READY'},
    {'name': 'paddleocr_rec_trt_uint8', 'version': '1', 'state': 'READY'},
]


class _Session:
    def __init__(self, log: list[tuple[str, Any]]) -> None:
        self.log = log

    async def execute(self, statement: Any, params: Any = None) -> None:
        self.log.append((str(statement), params))

    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


@pytest.fixture
def writes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    log: list[tuple[str, Any]] = []
    monkeypatch.setattr(serving_inventory, 'async_session_factory', lambda: lambda: _Session(log))

    @asynccontextmanager
    async def tx(session: Any, reason: str) -> Any:
        yield session

    monkeypatch.setattr(serving_inventory, 'deployment_tx', tx)
    monkeypatch.setenv('OP_FRAME_ENGINE_URL', 'engine-x:8001')
    return log


def _profile(monkeypatch: pytest.MonkeyPatch, body: dict[str, Any] | None) -> None:
    async def active() -> Any:
        return None if body is None else (SimpleNamespace(body=body), 3)

    monkeypatch.setattr(serving_inventory, 'active_serving_profile', active)


def _engine(seen: list[str], monkeypatch: pytest.MonkeyPatch) -> httpx.AsyncClient:
    """The engines' repository index (a fake ``EngineControl``) and their metrics (an httpx mock)."""

    class _Control:
        def __init__(self, url: str) -> None:
            self.url = url

        async def index(self) -> list[dict[str, Any]]:
            seen.append(f'{self.url} index')
            return INDEX

    monkeypatch.setattr(serving_inventory, 'EngineControl', _Control)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(f'{request.url.host}:{request.url.port}{request.url.path}')
        return httpx.Response(200, text='')

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _upserted(log: list[tuple[str, Any]]) -> list[tuple[str, str, str]]:
    return [
        (row['server'], row['model'], row['state'])
        for sql, params in log
        if sql.startswith('INSERT INTO serving_reports')
        for row in params
    ]


def _kept_servers(log: list[tuple[str, Any]]) -> list[list[str]]:
    return [
        params['servers']
        for sql, params in log
        if sql.startswith('DELETE FROM serving_reports WHERE NOT')
    ]


@pytest.mark.asyncio
async def test_no_active_profile_reports_the_default_server(
    monkeypatch: pytest.MonkeyPatch, writes: list[tuple[str, Any]]
) -> None:
    _profile(monkeypatch, None)
    seen: list[str] = []
    assert await serving_inventory.tick(client=_engine(seen, monkeypatch)) == {
        'servers': 1,
        'unreachable': 0,
    }
    assert seen == ['engine-x:8001 index', 'engine-x:8002/metrics']
    assert _upserted(writes) == [
        (DEFAULT_SERVER, 'identity_text_detector', 'ready'),
        (DEFAULT_SERVER, 'paddleocr_rec_trt_uint8', 'ready'),
    ]
    assert _kept_servers(writes) == [[DEFAULT_SERVER]]


@pytest.mark.asyncio
async def test_an_active_profile_reports_its_servers_and_drops_the_default_rows(
    monkeypatch: pytest.MonkeyPatch, writes: list[tuple[str, Any]]
) -> None:
    _profile(
        monkeypatch,
        {
            'servers': [
                {'name': 'gpu0', 'grpc_url': 'engine-a:8001', 'metrics_url': 'engine-a:8002'}
            ]
        },
    )
    seen: list[str] = []
    assert await serving_inventory.tick(client=_engine(seen, monkeypatch)) == {
        'servers': 1,
        'unreachable': 0,
    }
    assert seen == ['engine-a:8001 index', 'engine-a:8002/metrics']
    assert {server for server, _, _ in _upserted(writes)} == {'gpu0'}
    assert _kept_servers(writes) == [['gpu0']]


def test_the_default_server_is_the_engines_address(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_FRAME_ENGINE_URL', 'engine-z:8001')
    assert serving_inventory.servers_of(None) == (
        [
            {
                'name': DEFAULT_SERVER,
                'grpc_url': 'engine-z:8001',
                'metrics_url': 'engine-z:8002',
            }
        ],
        {},
    )


@pytest.mark.asyncio
async def test_a_model_with_no_weights_on_disk_is_not_reported_as_serving_or_loadable(
    monkeypatch: pytest.MonkeyPatch, writes: list[tuple[str, Any]]
) -> None:
    """The engine lists a model directory that holds only its config (the weights were never installed)
    with no version and state UNAVAILABLE, reason unloaded. That is the plate detector of an install
    that supplied none; reporting it would make the capability document call it built."""
    _profile(monkeypatch, None)
    seen: list[str] = []
    client = _engine(seen, monkeypatch)
    monkeypatch.setattr(
        serving_inventory.EngineControl,
        'index',
        lambda self: _async(
            [
                {'name': 'identity_text_detector', 'version': '', 'state': 'UNAVAILABLE'},
                {'name': 'paddleocr_rec_trt_uint8', 'version': '1', 'state': 'READY'},
            ]
        ),
    )
    await serving_inventory.tick(client=client)
    assert [m for _, m, _ in _upserted(writes)] == ['paddleocr_rec_trt_uint8']


async def _async(value: Any) -> Any:
    return value
