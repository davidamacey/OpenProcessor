"""Make room on a real GPU: with the card full, a load that needs room unloads one idle model and serves.

Run (GPU tier, on a card of any size: the test holds memory on the engine's card itself, found by the UUID the
engine reports on its metrics port, ``OP_FRAME_ENGINE_METRICS_PORT``):

    OP_TEST_FRAME_ENGINE_GRPC=<engine host:port> \\
        .venv/bin/python -m pytest tests/gpu/test_gpu_make_room.py -q --no-cov -m gpu

The models the stack preloaded are unloaded first, so that the text tower, loaded here before any other, is the
least recently used one, and are loaded again at the end. The memory held (``card_ballast.py``) is sized with the
text tower loaded: the engine gives the memory its pools cache back to the card around a load, so what the card
reports free is exact then, and not after an unload. It leaves the next model short, and stays held until that
model serves, so only an unload can have made the room. An unreachable engine or a load refused for any other
reason than the card's memory FAILS the test.
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import TYPE_CHECKING

import pytest

from scripts.bench.model_vram_table import TICK_S
from src.clients import model_residency
from src.clients.engine_control import EngineControl, EngineControlError
from src.config.env import env_int
from src.config.faces import FRAME_ENGINE_FACE_DETECTOR, FRAME_ENGINE_FACE_RECOGNISER
from src.config.settings import ServedModels
from src.services.models import idle_unload as rules, server_status
from tests.gpu import card_ballast


if TYPE_CHECKING:
    from collections.abc import Collection


pytestmark = pytest.mark.gpu

#: Loaded before the card is filled: it holds the most memory, so unloading it alone makes room.
FIRST = ServedModels.PE_TEXT_MODEL
#: The model the memory held here is sized to refuse.
SECOND = ServedModels.PE_IMAGE_MODEL
#: Loaded in this order beside the first until the card refuses one.
FILL_ORDER = (
    SECOND,
    ServedModels.PE_CROP_MODEL,
    'paddleocr_det_trt_uint8',
    'paddleocr_rec_trt_uint8',
    ServedModels.YOLO_MODEL,
    FRAME_ENGINE_FACE_DETECTOR,
    FRAME_ENGINE_FACE_RECOGNISER,
    ServedModels.CLIP_IMAGE_MODEL,
    ServedModels.CLIP_TEXT_MODEL,
    ServedModels.POSE_MODEL,
    'plate_detector',
    'plate_reader',
)

_LISTED_READS = 8
_MIB = 1024 * 1024


async def _ready(control: EngineControl) -> set[str]:
    return {row['name'] for row in await control.index() if row['state'] == 'READY'}


async def _engine_memory(model: str) -> tuple[str, int]:
    """The UUID of the engine's card and the bytes the engine lists for the loaded ``model``. The engine sets
    the figure on its health tick, so it is taken when two readings a tick apart agree."""
    last = None
    for _ in range(_LISTED_READS):
        await asyncio.sleep(TICK_S)
        memory = await server_status.read_engine_memory()
        assert memory is not None, 'the metrics of the engine cannot be read'
        assert memory.card is not None, (
            'the engine names no card (op_frame_engine_card_memory_bytes)'
        )
        now = memory.model_bytes.get(model)
        if now is not None and now == last:
            return memory.card.gpu_uuid, now
        last = now
    pytest.fail(f'the engine lists no settled size for {model}: {last}')


async def _fill_until_refused(control: EngineControl) -> str:
    listed = {row['name'] for row in await control.index()}
    for name in (n for n in FILL_ORDER if n in listed):
        try:
            await control.load(name)
        except EngineControlError as exc:
            if not exc.card_full:
                raise
            return name
    pytest.fail('the card held every model: no load was refused, so nothing needed room')


async def _a_refused_load_unloads_the_first(control: EngineControl) -> None:
    refused = await _fill_until_refused(control)
    evicted: list[str] = []

    async def evict(wanted: str, keep: Collection[str]) -> list[str]:
        # "now" is moved past the idle floor instead of waiting for it (the offline tests cover it)
        freed = await rules.make_room(
            control,
            wanted,
            keep,
            [
                row['name']
                for row in await control.index()
                if model_residency.loads_on_demand(row['name'])
            ],
            now=time.time() + rules.EVICT_IDLE_FLOOR_S,
        )
        evicted.extend(freed)
        return freed

    assert await model_residency.ensure_loaded(refused, make_room=evict) is True
    assert evicted == [FIRST]
    assert await control.is_ready(refused)


async def _make_room_on_a_full_card() -> None:
    control = EngineControl()
    preloaded = await _ready(control)
    for name in preloaded:
        await control.unload(name)
    try:
        await control.load(SECOND)
        _, second = await _engine_memory(SECOND)
        await control.unload(SECOND)
        await control.load(FIRST)
        card, first = await _engine_memory(FIRST)
        with card_ballast.on_card(card) as ballast:
            ballast.hold(
                card_ballast.ballast_bytes(
                    free=ballast.free_bytes(),
                    reserve=env_int('OP_FRAME_ENGINE_VRAM_RESERVE_MIB', 1024, minimum=0) * _MIB,
                    first=first,
                    second=second,
                )
            )
            await _a_refused_load_unloads_the_first(control)
    finally:
        for name in await _ready(control) - preloaded:
            await control.unload(name)
        for name in preloaded:
            # the stack loads on demand, so another caller may load one while this puts the others back:
            # ensure_loaded takes that load for its own, where a second load call is refused
            if not await model_residency.ensure_loaded(name) and not await control.is_ready(name):
                await control.load(name)


# it loads every model of the stack: 330 to 375 s on the round host, near the tier's 400
@pytest.mark.timeout(1200)
def test_a_full_card_makes_room_by_unloading_one_idle_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = os.environ.get('OP_TEST_MODEL_GRPC') or os.environ.get('OP_TEST_FRAME_ENGINE_GRPC')
    assert url, 'GPU tier needs the engine gRPC address in OP_TEST_FRAME_ENGINE_GRPC'
    monkeypatch.setenv('OP_FRAME_ENGINE_URL', url)
    asyncio.run(_make_room_on_a_full_card())
