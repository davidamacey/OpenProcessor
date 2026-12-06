"""``op.periodic.serving_inventory`` reads the single default server when no serving profile is active.

With no profile the deployment serves from ``TRITON_URL`` (docs/ARCHITECTURE.md, "Serving profile and the
Triton router"); an inventory that read nothing left ``serving_reports`` empty, so the capability document said
every model was unbuilt on a default install (ch18 gate B1). Offline: the database writes are recorded by a fake
session and Triton is an ``httpx.MockTransport``.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from src.clients.triton_router import DEFAULT_SERVER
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
    monkeypatch.setattr(
        serving_inventory, 'get_settings', lambda: SimpleNamespace(triton_url='triton-x:8001')
    )
    return log


def _profile(monkeypatch: pytest.MonkeyPatch, body: dict[str, Any] | None) -> None:
    async def active() -> Any:
        return None if body is None else (SimpleNamespace(body=body), 3)

    monkeypatch.setattr(serving_inventory, 'active_serving_profile', active)


def _triton(seen: list[str]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(f'{request.url.host}:{request.url.port}{request.url.path}')
        if request.url.path == '/v2/repository/index':
            return httpx.Response(200, json=INDEX)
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
    assert await serving_inventory.tick(client=_triton(seen)) == {'servers': 1, 'unreachable': 0}
    assert seen == ['triton-x:8000/v2/repository/index', 'triton-x:8002/metrics']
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
                {'name': 'gpu0', 'grpc_url': 'triton-a:8001', 'metrics_url': 'triton-a:8002'}
            ]
        },
    )
    seen: list[str] = []
    assert await serving_inventory.tick(client=_triton(seen)) == {'servers': 1, 'unreachable': 0}
    assert seen == ['triton-a:8000/v2/repository/index', 'triton-a:8002/metrics']
    assert {server for server, _, _ in _upserted(writes)} == {'gpu0'}
    assert _kept_servers(writes) == [['gpu0']]


def test_the_default_server_is_the_settings_address(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        serving_inventory, 'get_settings', lambda: SimpleNamespace(triton_url='triton-server:8001')
    )
    assert serving_inventory.servers_of(None) == (
        [
            {
                'name': DEFAULT_SERVER,
                'grpc_url': 'triton-server:8001',
                'metrics_url': 'triton-server:8002',
            }
        ],
        {},
    )
