"""The 30 s memo of a detector's input size is dropped where this process loads, unloads or
reloads that model, so a model promoted at a new size is not read at the old one."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest

from src.routers import models_lifecycle
from src.routers.curation.train import promote as promote_router
from src.services import engine_inference
from src.services.models import model_control
from tests._engine_fake import HoldsEveryModel


if TYPE_CHECKING:
    from collections.abc import Iterator


MODEL = 'det_trt'


def _config(size: int) -> dict[str, Any]:
    return {'input': [{'name': 'images', 'dims': ['3', str(size), str(size)]}]}


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, int]]:
    """The frame engine answers the size in ``served['size']``; the memo starts empty and ends empty."""
    state = {'size': 640}

    async def config(_self: object, _name: str) -> dict[str, Any]:
        return _config(state['size'])

    monkeypatch.setattr(model_control.ModelControlService, 'get_model_config', config)
    monkeypatch.setattr('src.clients.engine_control.EngineControl', HoldsEveryModel)
    engine_inference._served.clear()
    yield state
    engine_inference._served.clear()


async def _size() -> int:
    return (await engine_inference.detector_spec(MODEL)).input_size


@pytest.mark.asyncio
async def test_the_size_is_kept_while_nothing_swaps_the_model(
    served: dict[str, int],
) -> None:
    assert await _size() == 640
    served['size'] = 1280
    assert await _size() == 640


@pytest.mark.asyncio
async def test_the_load_route_drops_the_kept_size(
    served: dict[str, int], monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    (tmp_path / MODEL).mkdir()
    monkeypatch.setattr(models_lifecycle, 'ENGINE_MODELS_DIR', tmp_path)
    monkeypatch.setattr(models_lifecycle, 'set_explicitly_unloaded', lambda *_a: None)
    monkeypatch.setattr(
        model_control.ModelControlService, 'load_model', AsyncMock(return_value=(True, 'ok'))
    )
    assert await _size() == 640
    served['size'] = 1280
    await models_lifecycle.load_model(MODEL)
    assert await _size() == 1280


@pytest.mark.asyncio
async def test_the_unload_route_drops_the_kept_size(
    served: dict[str, int], monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setattr(models_lifecycle, 'ENGINE_MODELS_DIR', tmp_path)
    monkeypatch.setattr(models_lifecycle, 'set_explicitly_unloaded', lambda *_a: None)
    monkeypatch.setattr(models_lifecycle, 'check_unload', AsyncMock())
    monkeypatch.setattr(
        model_control.ModelControlService, 'unload_model', AsyncMock(return_value=(True, 'ok'))
    )
    assert await _size() == 640
    served['size'] = 1280
    await models_lifecycle.unload_model(MODEL, force=False)
    assert await _size() == 1280


@pytest.mark.asyncio
async def test_the_reload_route_drops_the_size_of_every_reloaded_model(
    served: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        'src.services.training.model_reload.reload_promoted_models',
        AsyncMock(return_value={'status': 'ok', 'reloaded': [MODEL], 'failed': []}),
    )
    assert await _size() == 640
    served['size'] = 1280
    await promote_router.reload_promoted()
    assert await _size() == 1280
