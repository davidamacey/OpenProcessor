"""Model control and tensor inference on the frame engine's gRPC front.

The engine is a real gRPC server (``tests/clients/_engine_server.py``) that follows the engine's
repository and tensor rules, so the clients connect, load, unload, read and infer over a socket.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import grpc
import pytest
from clients._engine_server import CLIP_TEXT, PE_IMAGE, YOLO, Running
from clients._model_repo import write_model

from src.clients import engine_control, model_residency
from src.clients.engine_control import EngineControl, EngineControlError
from src.services.models import model_readiness
from src.services.models.model_control import ModelControlService
from src.services.training.model_load import ModelLoadControl
from src.utils.retry import RetryExhaustedError
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from pathlib import Path

# the conftest replaces this method for every test (no real server); these tests read it as it is
_GET_MODEL_CONFIG = ModelControlService.get_model_config

# ---------------------------------------------------------------- ensure_loaded


@pytest.mark.asyncio
async def test_a_model_is_loaded_on_the_engine_once(engine: Running) -> None:
    assert await model_residency.ensure_loaded(YOLO) is True
    assert engine.engine.states[YOLO] == 'READY'
    assert [c for c in engine.engine.calls if c[0] == 'load'] == [('load', YOLO)]
    assert await model_residency.ensure_loaded(YOLO) is False  # READY: no second load
    assert [c for c in engine.engine.calls if c[0] == 'load'] == [('load', YOLO)]


@pytest.mark.asyncio
async def test_load_unloaded_loads_every_model_that_is_not_ready(engine: Running) -> None:
    assert await model_residency.load_unloaded([YOLO, CLIP_TEXT]) == [YOLO, CLIP_TEXT]
    assert {engine.engine.states[YOLO], engine.engine.states[CLIP_TEXT]} == {'READY'}


@pytest.mark.asyncio
async def test_a_load_the_engine_refuses_fails_with_its_reason(engine: Running) -> None:
    engine.engine.load_error[YOLO] = (
        grpc.StatusCode.RESOURCE_EXHAUSTED,
        'yolo26_small_trt: needs 5.0 GiB of 3.1 GiB free',
    )
    with pytest.raises(EngineControlError) as raised:
        await model_residency.ensure_loaded(YOLO)
    assert 'RESOURCE_EXHAUSTED' in str(raised.value)
    assert 'needs 5.0 GiB of 3.1 GiB free' in str(raised.value)
    assert isinstance(raised.value, RetryExhaustedError)  # a 503, like any model-server outage


@pytest.mark.asyncio
async def test_a_model_another_caller_is_loading_is_waited_for(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_residency, 'LOADING_POLL_S', 0.01)
    engine.engine.states[YOLO] = 'LOADING'
    engine.engine.ready_on_index[YOLO] = 3
    assert await model_residency.ensure_loaded(YOLO) is True
    assert [c for c in engine.engine.calls if c[0] == 'index'] == [('index', '')] * 3
    assert [c for c in engine.engine.calls if c[0] == 'load'] == [('load', YOLO)]


@pytest.mark.asyncio
async def test_a_model_that_turns_ready_between_two_reads_is_ready(engine: Running) -> None:
    """The load is refused because another caller's load is running, and that load ends before the
    engine is asked again: the first read after the refusal already says READY."""
    engine.engine.states[YOLO] = 'LOADING'
    engine.engine.ready_on_index[YOLO] = 1
    assert await model_residency.ensure_loaded(YOLO) is True


@pytest.mark.asyncio
async def test_a_failed_load_that_is_not_loading_raises(engine: Running) -> None:
    engine.engine.load_error[YOLO] = (grpc.StatusCode.INTERNAL, 'kernel area not built')
    with pytest.raises(EngineControlError, match='kernel area not built'):
        await model_residency.ensure_loaded(YOLO)


@pytest.mark.asyncio
async def test_an_engine_that_is_down_fails_closed_with_a_reason(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine.stop()
    started = time.monotonic()
    with pytest.raises(EngineControlError, match='UNAVAILABLE'):
        await model_residency.ensure_loaded(YOLO)
    assert time.monotonic() - started < engine_control.READY_TIMEOUT_S


@pytest.mark.asyncio
async def test_a_call_the_engine_does_not_answer_in_time_fails_with_the_deadline(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine.engine.ready_delay_s = 1.0
    monkeypatch.setattr(engine_control, 'READY_TIMEOUT_S', 0.2)
    with pytest.raises(EngineControlError, match='DEADLINE_EXCEEDED'):
        await EngineControl().is_ready(YOLO)


# ---------------------------------------------------------------- ModelControlService


@pytest.mark.asyncio
async def test_load_of_a_ready_native_model_unloads_it_first_as_load_model_safely_does(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine.engine.states[YOLO] = 'READY'
    assert await ModelControlService().load_model(YOLO) == (
        True,
        f'Model {YOLO} loaded successfully',
    )
    # the second 'ready' is residency's own look before it loads
    assert [c[0] for c in engine.engine.calls] == ['ready', 'unload', 'ready', 'load']
    assert engine.engine.states[YOLO] == 'READY'


@pytest.mark.asyncio
async def test_load_that_the_engine_refuses_answers_false_with_the_reason(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine.engine.load_error[YOLO] = (grpc.StatusCode.RESOURCE_EXHAUSTED, 'over budget')
    done, message = await ModelControlService().load_model(YOLO)
    assert done is False
    assert 'over budget' in message


@pytest.mark.asyncio
async def test_unload_statistics_and_config_of_a_native_model_go_to_the_engine(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine.engine.states[YOLO] = 'READY'
    control = ModelControlService()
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
    engine.stop()
    with pytest.raises(UpstreamError) as raised:
        await ModelControlService().get_model_statistics(YOLO)
    assert raised.value.reason == 'engine_unavailable'


@pytest.mark.asyncio
async def test_the_index_is_the_engines_rows(engine: Running) -> None:
    engine.engine.states[CLIP_TEXT] = 'READY'
    rows = {r['name']: r for r in await ModelControlService().get_repository_index()}
    assert rows[YOLO]['state'] == 'UNAVAILABLE'  # the engine's word: never loaded
    assert rows[YOLO]['reason'] == 'unloaded'
    assert rows[CLIP_TEXT]['state'] == 'READY'


@pytest.mark.asyncio
async def test_a_model_never_loaded_is_loadable_on_demand_not_missing(engine: Running) -> None:
    index = await ModelControlService().get_repository_index()
    bad, unloaded = model_readiness.unserved_models(index, [YOLO, PE_IMAGE])
    assert bad == []
    assert unloaded == [YOLO, PE_IMAGE]  # a call loads them on the engine


@pytest.mark.asyncio
async def test_an_engine_that_is_down_makes_the_index_unavailable_not_empty(
    engine: Running,
) -> None:
    engine.stop()
    with pytest.raises(UpstreamError) as raised:
        await ModelControlService().get_repository_index()
    assert raised.value.reason == 'engine_unavailable'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('state', 'reason', 'embeds'),
    [('', '', True), ('READY', '', True), ('UNAVAILABLE', 'load failed: no engine', False)],
    ids=['never loaded', 'ready', 'a load that failed'],
)
async def test_the_region_worker_embeds_boxes_whenever_the_crop_encoder_can_be_loaded(
    engine: Running,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    state: str,
    reason: str,
    embeds: bool,
) -> None:
    from scripts.curation.worker import runner
    from src.app.resources import AppResources
    from src.clients.pe_encoder import PE_CROP_MODEL

    write_model(tmp_path, PE_CROP_MODEL, 'pe')
    monkeypatch.setattr(AppResources, 'frame_engine_pool', object())
    engine.engine.states[PE_CROP_MODEL] = state
    if reason:
        engine.engine.reasons[PE_CROP_MODEL] = reason

    found = await runner._build_region_embedder()

    # an index that could not be read keeps the embedder too, so two cases would pass unasked
    assert ('index', '') in engine.engine.calls
    assert (found is AppResources.frame_engine_pool) if embeds else (found is None)


@pytest.mark.asyncio
async def test_the_region_worker_keeps_the_embedder_when_the_engine_cannot_be_asked_at_start(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.curation.worker import runner
    from src.app.resources import AppResources

    monkeypatch.setattr(AppResources, 'frame_engine_pool', object())
    engine.stop()

    assert await runner._build_region_embedder() is AppResources.frame_engine_pool


@pytest.mark.asyncio
@pytest.mark.parametrize('by', ['name', 'promotion'])
async def test_a_load_a_person_asked_for_unloads_an_idle_model_on_a_full_card(
    engine: Running, by: str
) -> None:
    engine.engine.states[PE_IMAGE] = 'READY'
    engine.engine.last_inference[PE_IMAGE] = int((time.time() - 600) * 1000)
    engine.engine.capacity = 1

    if by == 'name':
        ok, message = await ModelControlService().load_model(YOLO)
        assert ok, message
    else:
        assert await ModelLoadControl()._load_on_engine(YOLO) is True

    assert ('unload', PE_IMAGE) in engine.engine.calls
    assert engine.engine.states[YOLO] == 'READY'


@pytest.mark.asyncio
async def test_a_load_queued_past_the_call_deadline_is_waited_for_while_it_reads_loading(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(engine_control, 'LOAD_TIMEOUT_S', 0.2)
    monkeypatch.setattr(engine_control, 'LOAD_POLL_S', 0.05)
    engine.engine.load_takes_s = 0.8
    await EngineControl().load(YOLO)
    assert engine.engine.states[YOLO] == 'READY'


@pytest.mark.asyncio
async def test_a_load_past_the_whole_wait_fails_with_the_deadline(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(engine_control, 'LOAD_TIMEOUT_S', 0.2)
    monkeypatch.setattr(engine_control, 'LOAD_WAIT_S', 0.4)
    monkeypatch.setattr(engine_control, 'LOAD_POLL_S', 0.05)
    engine.engine.load_takes_s = 3.0
    with pytest.raises(EngineControlError, match='DEADLINE_EXCEEDED'):
        await EngineControl().load(YOLO)
