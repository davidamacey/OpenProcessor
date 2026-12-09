"""ModelControlService reports an engine failure as a not-ready result or a typed UpstreamError
(never an empty repository) and lets programming errors surface."""

from __future__ import annotations

from typing import Any

import pytest

from src.clients import engine_control
from src.clients.engine_control import EngineControlError
from src.services.models.model_control import ModelControlService
from src.utils.upstream_errors import UpstreamError


def _down(monkeypatch: pytest.MonkeyPatch, exc: Exception) -> ModelControlService:
    async def fail(*_a: Any, **_k: Any) -> Any:
        raise exc

    for call in ('index', 'statistics', 'is_ready', 'load', 'unload', 'config'):
        monkeypatch.setattr(engine_control.EngineControl, call, fail)
    return ModelControlService()


@pytest.mark.asyncio
async def test_an_unreachable_engine_is_not_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    from tritonclient.utils import InferenceServerException

    async def fail_client(*_a: Any, **_k: Any) -> Any:
        raise InferenceServerException('down')

    class _Client:
        async def is_server_ready(self, **_k: Any) -> bool:
            return await fail_client()

        async def close(self) -> None:
            return None

    monkeypatch.setattr('tritonclient.grpc.aio.InferenceServerClient', lambda **_k: _Client())
    assert await ModelControlService().server_ready() is False


@pytest.mark.asyncio
async def test_an_unreachable_repository_index_raises_not_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = _down(monkeypatch, EngineControlError('down'))
    with pytest.raises(UpstreamError) as caught:
        await svc.get_repository_index()
    assert caught.value.reason == 'engine_unavailable'


@pytest.mark.asyncio
async def test_unreachable_statistics_raise_upstream_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = _down(monkeypatch, EngineControlError('down'))
    with pytest.raises(UpstreamError):
        await svc.get_model_statistics('m')


@pytest.mark.asyncio
async def test_a_refused_load_or_unload_is_a_result_not_an_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = _down(monkeypatch, EngineControlError('refused'))
    ok, why = await svc.load_model('m')
    assert (ok, 'refused' in why) == (False, True)
    ok, why = await svc.unload_model('m')
    assert (ok, 'refused' in why) == (False, True)


@pytest.mark.asyncio
async def test_a_bug_is_not_reported_as_the_engine_down(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = _down(monkeypatch, RuntimeError('bug'))
    with pytest.raises(RuntimeError):
        await svc.get_repository_index()
    with pytest.raises(RuntimeError):
        await svc.load_model('m')
