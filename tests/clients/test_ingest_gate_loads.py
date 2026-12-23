"""The ingest gate makes the engine's models resident, unloading an idle one on a full card."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

import grpc
import pytest
from clients._engine_server import DEVICE_FULL
from curation.engine_fakes import Engine
from curation.ingest_fakes import _make_service

from src.clients.engine_control import CardClaimedError, EngineControlError
from src.clients.model_pool import AsyncModelPool
from src.core.exceptions import EngineUnavailableError
from src.services.curation import ingest_gpu_decode
from src.services.models import card_claim, residency


if TYPE_CHECKING:
    from pathlib import Path

    from clients._engine_server import Running

IDLE = 'paddleocr_det_trt_uint8'
NEEDED = ('primary_end2end', 'pe_image_encoder', 'pe_crop_encoder')


@pytest.mark.asyncio
async def test_a_full_card_does_not_leave_the_ingest_gate_closed(
    engine: Running, tmp_path: Path
) -> None:
    ingest_gpu_decode._READY.clear()
    service, _frame_engine = _make_service()
    service.frame_engine = Engine('ok', {})
    pool = AsyncModelPool(url=engine.url, pool_size=1)
    await pool.initialize()
    service.model_pool = pool
    engine.engine.states.update(dict.fromkeys(NEEDED, ''))
    assert await ingest_gpu_decode.engine_ready(service) is True
    loaded = [name for call, name in engine.engine.calls if call == 'load']
    assert loaded

    # the same gate on a card that holds those models only once an idle one is gone
    ingest_gpu_decode._READY.clear()
    engine.engine.states.update(dict.fromkeys(loaded, ''))
    engine.engine.states[IDLE] = 'READY'
    engine.engine.last_inference[IDLE] = int((time.time() - 600) * 1000)
    engine.engine.capacity = len(loaded)

    try:
        assert await ingest_gpu_decode.engine_ready(service) is True
        assert ('unload', IDLE) in engine.engine.calls
    finally:
        ingest_gpu_decode._READY.clear()
        await pool.close()


@pytest.mark.asyncio
async def test_a_long_model_load_refuses_the_request_instead_of_holding_it(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    """rr18: a batch waited 69 s for a load queued behind others, and its client had given up at 60 s."""
    ingest_gpu_decode._READY.clear()
    monkeypatch.setattr(ingest_gpu_decode, 'MODEL_LOAD_WAIT_S', 0.05)
    service, _frame_engine = _make_service()
    service.frame_engine = Engine('ok', {})
    pool = AsyncModelPool(url=engine.url, pool_size=1)
    await pool.initialize()
    service.model_pool = pool
    engine.engine.states.update(dict.fromkeys(NEEDED, ''))

    async def never_ends(*_models: object, **_keep: object) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(service, 'load_models', never_ends)
    try:
        assert await asyncio.wait_for(ingest_gpu_decode.engine_ready(service), 10) is False
        assert ingest_gpu_decode._READY == {}
    finally:
        await pool.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('error', 'card_full', 'words'),
    [
        (
            (grpc.StatusCode.INTERNAL, 'primary_end2end: a tensor is missing'),
            False,
            'tensor is missing',
        ),
        ((grpc.StatusCode.RESOURCE_EXHAUSTED, DEVICE_FULL), True, 'no room for the model'),
    ],
)
async def test_a_model_that_does_not_load_is_named_and_is_not_one_still_loading(
    engine: Running, error: tuple[grpc.StatusCode, str], card_full: bool, words: str
) -> None:
    """A broken detector, or a card another program fills, was answered as "still loading" for ever."""
    ingest_gpu_decode._READY.clear()
    service, _frame_engine = _make_service()
    service.frame_engine = Engine('ok', {})
    pool = AsyncModelPool(url=engine.url, pool_size=1)
    await pool.initialize()
    service.model_pool = pool
    engine.engine.states.update(dict.fromkeys(NEEDED, ''))
    engine.engine.load_error['primary_end2end'] = error
    try:
        with pytest.raises(EngineUnavailableError, match=words) as refused:
            await ingest_gpu_decode.require_ready_engine(service)
    finally:
        await pool.close()
    failure = refused.value.load_failure
    assert failure is not None
    assert (failure.model, failure.card_full) == ('primary_end2end', card_full)


@pytest.mark.asyncio
async def test_an_engine_that_is_away_is_no_failed_load(engine: Running) -> None:
    engine.engine.states[IDLE] = ''
    engine.engine.load_error[IDLE] = (grpc.StatusCode.UNAVAILABLE, 'shutting down')
    with pytest.raises(EngineControlError) as refused:
        await residency.prepare([IDLE])
    assert refused.value.load_failure is None


@pytest.fixture
def card_held(monkeypatch: pytest.MonkeyPatch) -> None:
    async def held(wanted: str) -> None:
        raise CardClaimedError(wanted)

    monkeypatch.setattr(card_claim, 'may_load', held)


@pytest.mark.asyncio
@pytest.mark.usefixtures('card_held')
async def test_an_ingest_loads_nothing_while_a_job_holds_the_card(engine: Running) -> None:
    """An import loaded its models onto the card an engine build had claimed; the sequencer took them off again
    every pass and one load failed with a CUDA error."""
    ingest_gpu_decode._READY.clear()
    service, _frame_engine = _make_service()
    service.frame_engine = Engine('ok', {})
    pool = AsyncModelPool(url=engine.url, pool_size=1)
    await pool.initialize()
    service.model_pool = pool
    engine.engine.states.update(dict.fromkeys(NEEDED, ''))
    try:
        with pytest.raises(EngineUnavailableError) as refused:
            await ingest_gpu_decode.require_ready_engine(service)
        assert refused.value.load_failure is None  # the job's end brings the models back
        assert [name for call, name in engine.engine.calls if call == 'load'] == []
    finally:
        await pool.close()


@pytest.mark.asyncio
@pytest.mark.usefixtures('card_held')
async def test_a_call_a_person_makes_may_still_load_its_model(engine: Running) -> None:
    engine.engine.states[IDLE] = ''

    with pytest.raises(EngineUnavailableError):
        await residency.prepare_for_call([IDLE], for_person=False)
    assert await residency.prepare_for_call([IDLE], for_person=True) == [IDLE]
