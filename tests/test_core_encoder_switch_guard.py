"""A switch of ``OP_CORE_ENCODER`` is refused, before anything changes, while the target encoder's
engines are not READY (offline: the frame engine's repository index is a stub)."""

from __future__ import annotations

from typing import Any

import pytest

from src.config.settings import ServedModels
from src.domain.embedding_spaces import EmbeddingSpaceError
from src.services import core_library
from src.services.models.model_control import ModelControlService
from src.utils.upstream_errors import UpstreamError


pytestmark = pytest.mark.asyncio

MOBILECLIP = ('mobileclip2_s2_image_encoder', 'mobileclip2_s2_text_encoder')


def _index(monkeypatch: pytest.MonkeyPatch, entries: list[dict[str, str]]) -> None:
    async def index(_self: ModelControlService) -> list[dict[str, str]]:
        return entries

    monkeypatch.setattr(ModelControlService, 'get_repository_index', index)


@pytest.fixture(autouse=True)
def _mobileclip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ServedModels, 'CORE_ENCODER', 'mobileclip')
    monkeypatch.delenv('OP_REQUIRED_MODELS', raising=False)


async def test_engines_with_no_loadable_version_refuse_and_name_the_install_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the frame engine lists a model that has a config.pbtxt but no version folder without a state.
    _index(monkeypatch, [{'name': n} for n in MOBILECLIP])
    encoder = core_library.install_encoder()
    with pytest.raises(EmbeddingSpaceError) as raised:
        await core_library._require_engines_ready(encoder)
    detail = raised.value.detail
    assert all(n in detail for n in MOBILECLIP)
    assert './openprocessor models install --only mobileclip' in detail
    assert raised.value.code == 'embedding_model_unavailable'


async def test_an_unreachable_frame_engine_refuses_the_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def down(_self: ModelControlService) -> Any:
        raise UpstreamError('frame_engine', 'engine_unavailable')

    monkeypatch.setattr(ModelControlService, 'get_repository_index', down)
    with pytest.raises(EmbeddingSpaceError, match='the frame engine did not answer'):
        await core_library._require_engines_ready(core_library.install_encoder())


async def test_ready_engines_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # smoke: ready engines pass
    _index(monkeypatch, [{'name': n, 'version': '1', 'state': 'READY'} for n in MOBILECLIP])
    await core_library._require_engines_ready(core_library.install_encoder())


def _unloaded() -> list[dict[str, str]]:
    return [
        {'name': n, 'version': '1', 'state': 'UNAVAILABLE', 'reason': 'unloaded'}
        for n in MOBILECLIP
    ]


async def test_unloaded_engines_outside_the_start_list_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # smoke: unloaded engines outside the start list pass
    monkeypatch.setenv('OP_MODEL_PRELOAD', 'yolo11_small_trt_end2end')
    _index(monkeypatch, _unloaded())
    await core_library._require_engines_ready(core_library.install_encoder())


async def test_unloaded_engines_of_the_start_list_pass_and_loading_ones_refuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An idled or evicted model of the start list loads on its next use; one the engine is still
    loading is waited for."""
    monkeypatch.setenv('OP_MODEL_PRELOAD', ','.join(MOBILECLIP))
    _index(monkeypatch, _unloaded())
    await core_library._require_engines_ready(core_library.install_encoder())

    _index(monkeypatch, [{'name': n, 'version': '1', 'state': 'LOADING'} for n in MOBILECLIP])
    with pytest.raises(EmbeddingSpaceError):
        await core_library._require_engines_ready(core_library.install_encoder())


async def test_missing_and_failed_engines_refuse_outside_the_start_list_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_MODEL_PRELOAD', 'yolo11_small_trt_end2end')
    failed = [{'name': MOBILECLIP[0], 'state': 'UNAVAILABLE', 'reason': 'failed to load'}]
    _index(monkeypatch, failed)
    with pytest.raises(EmbeddingSpaceError) as raised:
        await core_library._require_engines_ready(core_library.install_encoder())
    assert 'MISSING' in raised.value.detail
    assert 'UNAVAILABLE' in raised.value.detail
