"""Model control and text-tower inference addressed per model: a native family on the frame engine's
gRPC front, every other model on Triton.

The engine is a real gRPC server (``tests/clients/_engine_server.py``) that follows the engine's
repository and tensor rules, so the clients connect, load, unload, read and infer over a socket.
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any, cast

import grpc
import httpx
import pytest
from clients._engine_server import CLIP_TEXT, PE_IMAGE, YOLO, Running
from clients._model_repo import write_model

from src.clients import engine_control, model_residency, model_server
from src.clients.engine_control import EngineControl, EngineControlError
from src.services.models import model_readiness
from src.services.models.triton_control import TritonControlService
from src.utils.retry import RetryExhaustedError
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from pathlib import Path

# the conftest replaces this method for every test (no real server); these tests read it as it is
_GET_MODEL_CONFIG = TritonControlService.get_model_config


class _TritonAio:
    """The Triton pool's client; a model of a native family must never reach it."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.ready: set[str] = set()

    async def is_model_ready(self, name: str, client_timeout: float | None = None) -> bool:
        assert client_timeout
        self.calls.append(('ready', name))
        return name in self.ready

    async def load_model(self, name: str, client_timeout: float | None = None) -> None:
        assert client_timeout
        self.calls.append(('load', name))
        self.ready.add(name)


def _no_triton_http(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_a: Any, **_k: Any) -> None:
        pytest.fail('Triton HTTP was called for a native model')

    monkeypatch.setattr(httpx, 'AsyncClient', refuse)


# ---------------------------------------------------------------- ensure_loaded


@pytest.mark.asyncio
async def test_a_native_model_is_loaded_on_the_engine_and_triton_is_not_asked(
    engine: Running,
) -> None:
    triton = _TritonAio()
    assert await model_residency.ensure_loaded(triton, YOLO) is True
    assert engine.engine.states[YOLO] == 'READY'
    assert [c for c in engine.engine.calls if c[0] == 'load'] == [('load', YOLO)]
    assert triton.calls == []
    assert await model_residency.ensure_loaded(triton, YOLO) is False  # READY: no second load
    assert [c for c in engine.engine.calls if c[0] == 'load'] == [('load', YOLO)]


@pytest.mark.asyncio
async def test_a_model_of_another_family_is_loaded_on_triton_and_the_engine_is_not_asked(
    engine: Running,
) -> None:
    triton = _TritonAio()
    assert await model_residency.ensure_loaded(triton, PE_IMAGE) is True
    assert triton.calls == [('ready', PE_IMAGE), ('load', PE_IMAGE)]
    assert engine.engine.calls == []


@pytest.mark.asyncio
async def test_load_unloaded_asks_for_no_triton_client_when_every_model_is_the_engines(
    engine: Running,
) -> None:
    def no_client() -> Any:
        pytest.fail('a Triton client was asked for')

    assert await model_residency.load_unloaded(no_client, [YOLO, CLIP_TEXT]) == [YOLO, CLIP_TEXT]
    assert {engine.engine.states[YOLO], engine.engine.states[CLIP_TEXT]} == {'READY'}


@pytest.mark.asyncio
async def test_a_load_the_engine_refuses_fails_with_its_reason(engine: Running) -> None:
    engine.engine.load_error[YOLO] = (
        grpc.StatusCode.RESOURCE_EXHAUSTED,
        'yolo26_small_trt: needs 5.0 GiB of 3.1 GiB free',
    )
    with pytest.raises(EngineControlError) as raised:
        await model_residency.ensure_loaded(_TritonAio(), YOLO)
    assert 'RESOURCE_EXHAUSTED' in str(raised.value)
    assert 'needs 5.0 GiB of 3.1 GiB free' in str(raised.value)
    assert isinstance(raised.value, RetryExhaustedError)  # a 503, like any model-server outage


@pytest.mark.asyncio
async def test_a_model_another_caller_is_loading_is_waited_for(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_residency, 'LOADING_POLL_S', 0.05)
    engine.engine.states[YOLO] = 'LOADING'
    threading.Timer(0.3, lambda: engine.engine.states.__setitem__(YOLO, 'READY')).start()
    started = time.monotonic()
    assert await model_residency.ensure_loaded(_TritonAio(), YOLO) is True
    assert time.monotonic() - started >= 0.25
    assert [c for c in engine.engine.calls if c[0] == 'load'] == [('load', YOLO)]


@pytest.mark.asyncio
async def test_a_failed_load_that_is_not_loading_raises(engine: Running) -> None:
    engine.engine.load_error[YOLO] = (grpc.StatusCode.INTERNAL, 'kernel area not built')
    with pytest.raises(EngineControlError, match='kernel area not built'):
        await model_residency.ensure_loaded(_TritonAio(), YOLO)


@pytest.mark.asyncio
async def test_an_engine_that_is_down_fails_closed_with_a_reason(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine.stop()
    started = time.monotonic()
    with pytest.raises(EngineControlError, match='UNAVAILABLE'):
        await model_residency.ensure_loaded(_TritonAio(), YOLO)
    assert time.monotonic() - started < engine_control.READY_TIMEOUT_S


@pytest.mark.asyncio
async def test_a_call_the_engine_does_not_answer_in_time_fails_with_the_deadline(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine.engine.ready_delay_s = 1.0
    monkeypatch.setattr(engine_control, 'READY_TIMEOUT_S', 0.2)
    with pytest.raises(EngineControlError, match='DEADLINE_EXCEEDED'):
        await EngineControl().is_ready(YOLO)


# ---------------------------------------------------------------- TritonControlService


@pytest.mark.asyncio
async def test_load_of_a_ready_native_model_unloads_it_first_as_load_model_safely_does(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_triton_http(monkeypatch)
    engine.engine.states[YOLO] = 'READY'
    assert await TritonControlService().load_model(YOLO) == (
        True,
        f'Model {YOLO} loaded successfully',
    )
    assert [c[0] for c in engine.engine.calls] == ['ready', 'unload', 'load']
    assert engine.engine.states[YOLO] == 'READY'


@pytest.mark.asyncio
async def test_load_that_the_engine_refuses_answers_false_with_the_reason(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_triton_http(monkeypatch)
    engine.engine.load_error[YOLO] = (grpc.StatusCode.RESOURCE_EXHAUSTED, 'over budget')
    done, message = await TritonControlService().load_model(YOLO)
    assert done is False
    assert 'over budget' in message


@pytest.mark.asyncio
async def test_unload_statistics_and_config_of_a_native_model_go_to_the_engine(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_triton_http(monkeypatch)
    engine.engine.states[YOLO] = 'READY'
    control = TritonControlService()
    assert (await control.unload_model(YOLO))[0] is True
    assert engine.engine.states[YOLO] == 'UNAVAILABLE'
    stats = await control.get_model_statistics(YOLO)
    assert int(stats['model_stats'][0]['inference_count']) == 7
    config = await _GET_MODEL_CONFIG(control, YOLO)
    assert config is not None
    assert config['input'][0]['dims'] == ['3', '224', '224']  # the shape readiness reads


@pytest.mark.asyncio
async def test_a_statistics_read_the_engine_cannot_answer_is_an_upstream_error(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_triton_http(monkeypatch)
    engine.stop()
    with pytest.raises(UpstreamError) as raised:
        await TritonControlService().get_model_statistics(YOLO)
    assert raised.value.reason == 'engine_unavailable'


async def _merged_index(engine: Running, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    async def triton_index(_self: object) -> list[dict[str, Any]]:
        return [
            {
                'name': YOLO,
                'version': '1',
                'state': 'READY',
                'reason': '',
            },  # Triton's stale plan: not served
            {'name': PE_IMAGE, 'version': '1', 'state': 'READY', 'reason': ''},
            {
                'name': 'identity_text_reader',
                'version': '1',
                'state': 'UNAVAILABLE',
                'reason': 'unloaded',
            },
        ]

    monkeypatch.setattr(TritonControlService, '_triton_index', triton_index)
    return await TritonControlService().get_repository_index()


@pytest.mark.asyncio
async def test_the_index_is_each_models_row_from_the_server_that_serves_it(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine.engine.states[CLIP_TEXT] = 'READY'
    rows = {r['name']: r for r in await _merged_index(engine, monkeypatch)}
    assert (
        rows[YOLO]['state'] == 'UNAVAILABLE'
    )  # the engine's word: never loaded, as Triton words it
    assert rows[YOLO]['reason'] == 'unloaded'
    assert rows[CLIP_TEXT]['state'] == 'READY'
    assert rows[PE_IMAGE]['state'] == 'READY'  # Triton's, its family is not native
    assert rows['identity_text_reader']['state'] == 'UNAVAILABLE'
    assert [r['name'] for r in rows.values()].count(YOLO) == 1


@pytest.mark.asyncio
async def test_a_native_model_never_loaded_is_loadable_on_demand_not_missing(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = await _merged_index(engine, monkeypatch)
    bad, unloaded = model_readiness.unserved_models(index, [YOLO, PE_IMAGE])
    assert bad == []
    assert unloaded == [YOLO]  # a call loads it on the engine


@pytest.mark.asyncio
async def test_a_native_model_whose_manifest_cannot_be_read_is_reported_with_the_reason(
    engine: Running, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / YOLO / '1' / 'model.json').write_text('{', encoding='utf-8')
    index = await _merged_index(engine, monkeypatch)
    bad, _ = model_readiness.unserved_models(index, [YOLO])
    assert [b['name'] for b in bad] == [YOLO]
    assert 'cannot read the family' in bad[0]['reason']


@pytest.mark.asyncio
async def test_the_engine_is_not_asked_while_no_family_is_named(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(model_server.NATIVE_FAMILIES_ENV)
    rows = await _merged_index(engine, monkeypatch)
    assert {r['name'] for r in rows} == {YOLO, PE_IMAGE, 'identity_text_reader'}
    assert engine.engine.calls == []


@pytest.mark.asyncio
async def test_an_engine_that_is_down_makes_the_index_unavailable_not_empty(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine.stop()
    with pytest.raises(UpstreamError) as raised:
        await _merged_index(engine, monkeypatch)
    assert raised.value.reason == 'engine_unavailable'


@pytest.mark.asyncio
async def test_the_region_worker_asks_the_engine_whether_a_native_crop_encoder_is_ready(
    engine: Running, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.curation.worker import runner
    from src.app.resources import AppResources
    from src.clients.pe_encoder import PE_CROP_MODEL

    write_model(tmp_path, PE_CROP_MODEL, 'pe')
    monkeypatch.setenv(model_server.NATIVE_FAMILIES_ENV, 'pe')
    monkeypatch.setattr(AppResources, 'frame_engine_pool', object())
    engine.engine.states[PE_CROP_MODEL] = ''
    assert (
        await runner._build_region_embedder(cast('Any', _TritonAio())) is None
    )  # not loaded on the engine
    engine.engine.states[PE_CROP_MODEL] = 'READY'
    assert (
        await runner._build_region_embedder(cast('Any', _TritonAio()))
        is AppResources.frame_engine_pool
    )
