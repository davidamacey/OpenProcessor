"""The one entry that makes models ready: each is loaded when it is not; on a full card idle models go for it,
never one of the caller's own list.

The engine is the gRPC fake of ``tests/clients/_engine_server.py`` (``capacity`` models fit on its card,
``last_inference`` is each model's last call or its load).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from clients._engine_server import Engine, Running
from fastapi.testclient import TestClient

from src.config.settings import TritonModelConfig
from src.domain import model_sets
from src.services.models import residency
from tests._suppression_fake import no_session


if TYPE_CHECKING:
    from collections.abc import Iterator


INGEST_SET = [
    *model_sets.models_of({'detect', 'faces', 'expressions', 'ocr', 'embed_frame'}, encoder='pe'),
    'pe_text_encoder',
]
CROP = 'pe_crop_encoder'
IMAGE = 'pe_image_encoder'
UPLOADED = 'my_parts_detector'
OCR_DET = 'paddleocr_det_trt_uint8'
CLIP_TEXT = 'mobileclip2_s2_text_encoder'


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> Iterator[Running]:
    running = Running(Engine(dict.fromkeys([*INGEST_SET, CROP, UPLOADED], '')))
    monkeypatch.setenv('OP_FRAME_ENGINE_URL', running.url)
    yield running
    running.stop()


def _resident(engine: Running, **used_s_ago: float) -> None:
    for name, ago in used_s_ago.items():
        engine.engine.states[name] = 'READY'
        engine.engine.last_inference[name] = int((time.time() - ago) * 1000)


def _calls(engine: Running, call: str) -> list[str]:
    return [name for made, name in engine.engine.calls if made == call]


def _ready(engine: Running) -> set[str]:
    return {name for name, state in engine.engine.states.items() if state == 'READY'}


@pytest.mark.asyncio
async def test_library_ingest_with_its_set_resident_loads_and_unloads_nothing(
    engine: Running,
) -> None:
    _resident(engine, **dict.fromkeys(INGEST_SET, 600.0))

    assert await residency.prepare(INGEST_SET) == []

    assert _calls(engine, 'load') == []
    assert _calls(engine, 'unload') == []


@pytest.mark.asyncio
async def test_a_job_on_a_full_card_unloads_the_least_recently_used_model_outside_its_list(
    engine: Running,
) -> None:
    """Any idle model may go, an uploaded detector too: every model loads again on its next use."""
    _resident(engine, **{OCR_DET: 500.0, UPLOADED: 900.0, IMAGE: 100.0})
    engine.engine.capacity = 3

    assert await residency.prepare([CROP]) == [CROP]

    assert _calls(engine, 'unload') == [UPLOADED]
    assert _ready(engine) == {OCR_DET, IMAGE, CROP}


@pytest.mark.asyncio
async def test_a_job_never_unloads_a_model_of_its_own_list(engine: Running) -> None:
    _resident(engine, **{IMAGE: 900.0, OCR_DET: 100.0})
    engine.engine.capacity = 2

    await residency.prepare([IMAGE, CROP])

    assert _calls(engine, 'unload') == [OCR_DET]
    assert _ready(engine) == {IMAGE, CROP}


@pytest.mark.asyncio
async def test_the_models_a_caller_keeps_stay_on_the_card(engine: Running) -> None:
    _resident(engine, **{IMAGE: 900.0, OCR_DET: 100.0})
    engine.engine.capacity = 2

    await residency.prepare([CROP], keep=[IMAGE])

    assert _calls(engine, 'unload') == [OCR_DET]


@pytest.mark.asyncio
async def test_two_alternating_jobs_reload_at_most_once_per_switch(engine: Running) -> None:
    engine.engine.capacity = 1
    for job in (IMAGE, CROP, IMAGE, CROP):
        before = len(_calls(engine, 'unload'))
        assert await residency.prepare([job]) == [job]
        assert len(_calls(engine, 'unload')) - before <= 1
        assert _ready(engine) == {job}
        engine.engine.last_inference[job] -= 60_000  # the job's last call is past the idle floor


@pytest.fixture
def client() -> Iterator[TestClient]:
    from src.main import app

    with no_session():
        yield TestClient(app, raise_server_exceptions=False)


def _search_by_words(client: TestClient, engine: Running, monkeypatch: pytest.MonkeyPatch) -> Any:
    """``/embed/text`` with MobileCLIP, whose text tower is called by the sync client, on a card that holds
    one model."""
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    # the tokenizer files are in the image, not in the checkout; the fake engine reads no token
    monkeypatch.setattr(
        'src.services.clip_text_encoder.clip_text_tokens', lambda _q: np.zeros((1, 77), np.int64)
    )
    engine.engine.states[CLIP_TEXT] = ''
    engine.engine.capacity = 1
    return client.post('/embed/text', json={'text': 'a red car'}, params={'use_cache': False})


def test_a_text_search_unloads_an_idle_model_for_its_text_tower(
    client: TestClient, engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    _resident(engine, **{OCR_DET: 500.0})

    answer = _search_by_words(client, engine, monkeypatch)

    assert answer.status_code == 200, answer.text
    assert _calls(engine, 'unload') == [OCR_DET]
    assert _ready(engine) == {CLIP_TEXT}


def test_a_text_search_on_a_card_with_nothing_idle_is_a_typed_503(
    client: TestClient, engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    _resident(engine, **{OCR_DET: 0.0})

    answer = _search_by_words(client, engine, monkeypatch)

    assert answer.status_code == 503, answer.text
    assert answer.json()['detail']['error'] == 'model_memory_full'
    # what holds the card, and why it stays
    (held,) = answer.json()['detail']['resident']
    assert (held['name'], held['evictable'], held['held_by']) == (OCR_DET, False, 'in_use')
    assert answer.headers['Retry-After'] == '30'
    assert _calls(engine, 'unload') == []
