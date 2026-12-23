"""The ingest gate makes the engine's models resident, unloading an idle one on a full card."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

import pytest
from curation.engine_fakes import Engine
from curation.ingest_fakes import _make_service

from src.clients.model_pool import AsyncModelPool
from src.services.curation import ingest_gpu_decode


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
