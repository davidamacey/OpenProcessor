"""A promoted model an operator unloaded stays unloaded: the periodic reload
tick (and the startup reload) skip it; an explicit load, a promote or the
explicit reload route bring it back."""

from __future__ import annotations

import errno
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import httpx
import pytest

from src.services.training import triton_http
from src.services.training.triton_promote import TritonPromoter
from src.services.training.triton_reload import reload_promoted_models
from src.services.training.triton_repo import UNLOADED_MARKER, set_explicitly_unloaded


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def repo(tmp_path: Path, model_registry_fake) -> Path:
    model = tmp_path / 'cars__det'
    model.mkdir()
    model_registry_fake.promote('cars__det', owner='cars')
    return tmp_path


@pytest.fixture
def loads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Triton reports nothing READY; every ``/load`` is recorded and succeeds."""
    posted: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith('/repository/index'):
            return httpx.Response(200, json=[])
        if request.url.path.endswith('/ready'):
            return httpx.Response(400)  # not loaded: the safe load goes straight to the load
        posted.append(request.url.path)
        return httpx.Response(200)

    real = httpx.AsyncClient
    monkeypatch.setattr(
        triton_http.httpx,
        'AsyncClient',
        lambda **kw: real(transport=httpx.MockTransport(handler), **kw),
    )
    return posted


def _promoter(repo: Path) -> TritonPromoter:
    return TritonPromoter(triton_models_dir=repo, triton_http_url='http://triton')


@pytest.mark.asyncio
async def test_an_unloaded_model_is_not_reloaded_by_the_tick(repo: Path, loads: list[str]) -> None:
    set_explicitly_unloaded(repo / 'cars__det', True)
    for _ in range(2):
        result = await reload_promoted_models(_promoter(repo))
        assert result == {'status': 'ok', 'reloaded': [], 'failed': []}
    assert loads == []


@pytest.mark.asyncio
async def test_a_model_never_unloaded_is_reloaded(repo: Path, loads: list[str]) -> None:
    result = await reload_promoted_models(_promoter(repo))
    assert result['reloaded'] == ['cars__det']
    assert loads == ['/v2/repository/models/cars__det/load']


@pytest.mark.asyncio
async def test_the_explicit_reload_loads_it_and_clears_the_marker(
    repo: Path, loads: list[str]
) -> None:
    set_explicitly_unloaded(repo / 'cars__det', True)
    result = await reload_promoted_models(_promoter(repo), honor_unloaded=False)
    assert result['reloaded'] == ['cars__det']
    assert not (repo / 'cars__det' / UNLOADED_MARKER).exists()
    assert loads


@pytest.mark.asyncio
async def test_the_tick_reloads_from_a_read_only_model_repo(
    repo: Path, loads: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The periodic worker mounts the model repo read-only: the API owns the marker. A tick finds no
    marker (it skips a model that has one), so it has nothing to clear and must not write; even
    ``unlink(missing_ok=True)`` fails with EROFS on such a mount."""

    def read_only(_model_dir: Path, _unloaded: bool) -> None:
        raise OSError(errno.EROFS, 'Read-only file system')

    monkeypatch.setattr(triton_http, 'set_explicitly_unloaded', read_only)
    result = await reload_promoted_models(_promoter(repo))
    assert result == {'status': 'ok', 'reloaded': ['cars__det'], 'failed': []}
    assert loads == ['/v2/repository/models/cars__det/load']


@pytest.mark.asyncio
async def test_a_directory_without_a_live_promotion_is_never_reloaded(
    tmp_path: Path, loads: list[str]
) -> None:
    (tmp_path / 'core_model').mkdir()
    result = await reload_promoted_models(_promoter(tmp_path))
    assert result == {'status': 'ok', 'reloaded': [], 'failed': []}
    assert loads == []


def test_the_unload_route_records_the_marker(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from src.routers import models_lifecycle

    monkeypatch.setattr(models_lifecycle, 'TRITON_MODELS_DIR', repo)
    monkeypatch.setattr(models_lifecycle, 'check_unload', AsyncMock(return_value=False))

    class _Triton:
        async def unload_model(self, name: str) -> tuple[bool, str]:
            return True, f'{name} unloaded'

        async def load_model(self, name: str) -> tuple[bool, str]:
            return True, f'{name} loaded'

    monkeypatch.setattr(models_lifecycle, 'TritonControlService', _Triton)
    from src.main import app

    client = TestClient(app)
    assert client.post('/models/cars__det/unload').status_code == 200
    assert (repo / 'cars__det' / UNLOADED_MARKER).exists()
    assert client.post('/models/cars__det/load').status_code == 200
    assert not (repo / 'cars__det' / UNLOADED_MARKER).exists()
