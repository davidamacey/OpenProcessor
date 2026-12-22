"""Make room on a real GPU: with the card full, a load that needs room unloads one idle model and serves.

Run (GPU tier, on the 12 GB card: a card that holds every model below fails this test, because nothing is
refused there and nothing is proven):

    OP_TEST_FRAME_ENGINE_GRPC=<engine host:port> \\
        .venv/bin/python -m pytest tests/gpu/test_gpu_make_room.py -q --no-cov -m gpu

The models the stack preloaded are unloaded first, so that the first model loaded here is the least recently
used one, and are loaded again at the end. An unreachable engine or a load refused for any other reason than
the card's memory FAILS the test.
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import TYPE_CHECKING

import pytest

from src.clients import model_residency
from src.clients.engine_control import EngineControl, EngineControlError
from src.config.faces import FRAME_ENGINE_FACE_DETECTOR, FRAME_ENGINE_FACE_RECOGNISER
from src.config.settings import TritonModelConfig
from src.services.models import idle_unload as rules


if TYPE_CHECKING:
    from collections.abc import Collection


pytestmark = pytest.mark.gpu

#: Loaded in this order until the card refuses one. The text tower is first: it holds the most memory, so
#: unloading it alone makes room for any of the others.
FILL_ORDER = (
    TritonModelConfig.PE_TEXT_MODEL,
    TritonModelConfig.PE_IMAGE_MODEL,
    TritonModelConfig.PE_CROP_MODEL,
    'paddleocr_det_trt_uint8',
    'paddleocr_rec_trt_uint8',
    TritonModelConfig.YOLO_MODEL,
    FRAME_ENGINE_FACE_DETECTOR,
    FRAME_ENGINE_FACE_RECOGNISER,
    TritonModelConfig.CLIP_IMAGE_MODEL,
    TritonModelConfig.CLIP_TEXT_MODEL,
    TritonModelConfig.POSE_MODEL,
    'plate_detector',
    'plate_reader',
)


async def _ready(control: EngineControl) -> set[str]:
    return {row['name'] for row in await control.index() if row['state'] == 'READY'}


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


async def _make_room_on_a_full_card() -> None:
    control = EngineControl()
    preloaded = await _ready(control)
    for name in preloaded:
        await control.unload(name)
    try:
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
        assert len(evicted) == 1, evicted
        assert await control.is_ready(refused)
    finally:
        for name in await _ready(control) - preloaded:
            await control.unload(name)
        for name in preloaded - await _ready(control):
            await control.load(name)


def test_a_full_card_makes_room_by_unloading_one_idle_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = os.environ.get('OP_TEST_MODEL_GRPC') or os.environ.get('OP_TEST_FRAME_ENGINE_GRPC')
    assert url, 'GPU tier needs the engine gRPC address in OP_TEST_FRAME_ENGINE_GRPC'
    monkeypatch.setenv('OP_FRAME_ENGINE_URL', url)
    asyncio.run(_make_room_on_a_full_card())
