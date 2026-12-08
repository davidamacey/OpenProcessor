"""Which engine budget a caller gets: a request a person waits on gets
:data:`~src.clients.frame_engine.SYNC_DEADLINE_SECONDS`; a worker keeps the long
:data:`~src.clients.frame_engine.DEADLINE_SECONDS` (``engine_inference.run`` defaults to it)."""

from __future__ import annotations

import pytest

from src.clients import frame_engine
from src.services import engine_inference
from src.services.detection.cascade_detect import ocr_recognizer
from tests._engine_fake import FakeEngine, detect_outputs, install, ocr_outputs


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> FakeEngine:
    return install(monkeypatch)


@pytest.mark.asyncio
async def test_the_cascade_workers_ocr_read_keeps_the_long_budget(engine: FakeEngine) -> None:
    engine.outputs = ocr_outputs(['abc'])
    plan = ocr_recognizer._plan(limit='max', side=640, recogniser='r')
    await ocr_recognizer._read(b'picture', plan)
    assert engine.deadlines == [frame_engine.DEADLINE_SECONDS]


@pytest.mark.asyncio
async def test_a_route_call_gets_the_request_budget(engine: FakeEngine) -> None:
    engine.outputs = detect_outputs([[0.1, 0.2, 0.5, 0.8]], [0.9], [0])
    await engine_inference.detect(b'picture')
    assert engine.deadlines == [frame_engine.SYNC_DEADLINE_SECONDS]


def test_the_two_budgets_differ() -> None:
    assert frame_engine.SYNC_DEADLINE_SECONDS < frame_engine.DEADLINE_SECONDS
