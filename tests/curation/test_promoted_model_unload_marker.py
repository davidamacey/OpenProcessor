"""A promoted model an operator unloaded stays unloaded: the periodic reload
tick (and the startup reload) skip it; an explicit load, a promote or the
explicit reload route bring it back."""

from __future__ import annotations

import errno
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from curation.model_promote._helpers import FakeEngineControl
from src.services.training import model_load
from src.services.training.model_promote import ModelPromoter
from src.services.training.model_reload import reload_promoted_models
from src.services.training.unload_marker import UNLOADED_MARKER, set_explicitly_unloaded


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
    """The engine reports nothing READY; every load is recorded and succeeds."""
    return FakeEngineControl().install(monkeypatch).load_calls


def _promoter(repo: Path) -> ModelPromoter:
    return ModelPromoter(engine_models_dir=repo)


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
    assert loads == ['cars__det']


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

    monkeypatch.setattr(model_load, 'set_explicitly_unloaded', read_only)
    result = await reload_promoted_models(_promoter(repo))
    assert result == {'status': 'ok', 'reloaded': ['cars__det'], 'failed': []}
    assert loads == ['cars__det']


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

    monkeypatch.setattr(models_lifecycle, 'ENGINE_MODELS_DIR', repo)
    monkeypatch.setattr(models_lifecycle, 'check_unload', AsyncMock(return_value=False))

    class _ModelServer:
        async def unload_model(self, name: str) -> tuple[bool, str]:
            return True, f'{name} unloaded'

        async def load_model(self, name: str, *, for_person: bool = False) -> tuple[bool, str]:
            return True, f'{name} loaded'

    monkeypatch.setattr(models_lifecycle, 'ModelControlService', _ModelServer)
    from src.main import app

    client = TestClient(app)
    assert client.post('/models/cars__det/unload').status_code == 200
    assert (repo / 'cars__det' / UNLOADED_MARKER).exists()
    assert client.post('/models/cars__det/load').status_code == 200
    assert not (repo / 'cars__det' / UNLOADED_MARKER).exists()
