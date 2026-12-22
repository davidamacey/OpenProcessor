"""The region detector asks the frame engine to run the model inside given boxes (lane D4a)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.config import DetectionProfile
from src.core.exceptions import EngineUnavailableError
from src.domain import frame_engine_outputs as engine_out
from src.domain.suppression import SuppressionSettings
from src.services.curation.ingest_gpu_decode import (
    BRANCH_FAILED,
    CALL_FAILED,
    OVERLOADED,
    EngineFailure,
)
from src.services.detection.cascade_detect import region_detector as module
from src.services.detection.cascade_detect.region_detector import RegionDetector
from src.services.models import suppression as model_suppression


def _profile(**kw: Any) -> DetectionProfile:
    return DetectionProfile(
        name='test', detector_model='box_det', input_size=320, confidence_floor=0.3, **kw
    )


class _Engine:
    def __init__(self, answer: Any) -> None:
        self.answer = answer
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, pool: Any, photo: Any, plan: Any, boxes: Any, *, caller: str) -> Any:
        self.calls.append({'photo': photo, 'plan': plan, 'boxes': boxes, 'caller': caller})
        return self.answer


def _answer(rows: list[list[float]], scores: list[float], counts: list[int]) -> Any:
    outputs = {
        engine_out.REGION_BOXES: np.array(rows, np.float64).reshape(-1, 4),
        engine_out.REGION_SCORES: np.array(scores, np.float64),
        engine_out.REGION_CLASSES: np.zeros(len(scores), np.int32),
        engine_out.REGION_COUNTS: np.array(counts, np.int32),
    }
    return type('Answer', (), {'outputs': outputs})()


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> _Engine:
    fake = _Engine(_answer([[0.1, 0.2, 0.5, 0.6]], [0.9], [1]))
    monkeypatch.setattr(module, 'call_engine', fake)
    monkeypatch.setattr('src.app.resources.get_frame_engine_pool', lambda: object())
    return fake


@pytest.mark.asyncio
async def test_one_engine_call_with_the_objects_box_and_the_branch_region(
    engine: _Engine,
) -> None:
    found = await RegionDetector(_profile()).detect_batch_multi(b'photo', [(0.2, 0.2, 0.6, 0.8)])
    [call] = engine.calls
    assert call['plan'].branches == ('region',)
    spec = call['plan'].region_detector
    assert (spec.model, spec.input_size, spec.letterbox_fill) == ('box_det', 320, 114)
    assert spec.confidence_floor == 0.3
    assert call['boxes'].tolist() == [[0.2, 0.2, 0.6, 0.8]]
    [[cand]] = found
    assert cand.bbox_norm == (0.1, 0.2, 0.5, 0.6)
    assert cand.score == 0.9
    assert cand.source == 'box_det'


@pytest.mark.asyncio
async def test_the_region_plan_carries_what_the_user_stored_for_its_model(
    engine: _Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def stored(models: list[str]) -> dict[str, SuppressionSettings]:
        return {'box_det': SuppressionSettings(iou=0.3, max_det=40)}

    monkeypatch.setattr(model_suppression, 'stored_for', stored)
    await RegionDetector(_profile()).detect_batch_multi(b'photo', [(0.2, 0.2, 0.6, 0.8)])
    [call] = engine.calls
    assert call['plan'].region_detector.suppression == SuppressionSettings(
        conf=_profile().confidence_floor, iou=0.3, max_det=40
    )


@pytest.mark.asyncio
async def test_the_stored_settings_are_read_once_per_detector_not_once_per_photo(
    engine: _Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads: list[list[str]] = []

    async def stored(models: list[str]) -> dict[str, SuppressionSettings]:
        reads.append(models)
        return {}

    monkeypatch.setattr(model_suppression, 'stored_for', stored)
    detector = RegionDetector(_profile())
    for _ in range(3):
        await detector.detect_batch_multi(b'photo', [(0.2, 0.2, 0.6, 0.8)])
    assert len(engine.calls) == 3
    assert reads == [['box_det']]


@pytest.mark.asyncio
async def test_the_answer_is_split_back_per_given_box(engine: _Engine) -> None:
    engine.answer = _answer(
        [[0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.4, 0.4], [0.5, 0.5, 0.6, 0.6]],
        [0.5, 0.6, 0.7],
        [2, 0, 1],
    )
    found = await RegionDetector(_profile()).detect_batch_multi(
        b'photo', [(0, 0, 1, 1), (0, 0, 0.5, 0.5), (0.5, 0.5, 1, 1)]
    )
    assert [len(c) for c in found] == [2, 0, 1]
    assert found[2][0].score == 0.7


@pytest.mark.asyncio
async def test_an_engine_failure_is_a_miss_for_every_box(engine: _Engine) -> None:
    engine.answer = EngineFailure(BRANCH_FAILED, 'region failed')
    found = await RegionDetector(_profile()).detect_batch_multi(b'p', [(0, 0, 1, 1)] * 2)
    assert found == [[], []]


@pytest.mark.asyncio
@pytest.mark.parametrize('reason', [CALL_FAILED, OVERLOADED])
async def test_an_engine_that_cannot_take_the_photo_is_not_a_miss(
    engine: _Engine, reason: str
) -> None:
    """A "found nothing" would be written as the crop's verdict; the crop must stay pending."""
    engine.answer = EngineFailure(reason, 'frame engine not ready')
    with pytest.raises(EngineUnavailableError, match='not ready'):
        await RegionDetector(_profile()).detect_batch_multi(b'p', [(0, 0, 1, 1)])


@pytest.mark.asyncio
async def test_rows_that_do_not_match_the_counts_are_a_miss(engine: _Engine) -> None:
    engine.answer = _answer([[0.1, 0.1, 0.2, 0.2]], [0.5], [2])
    assert await RegionDetector(_profile()).detect_batch_multi(b'p', [(0, 0, 1, 1)]) == [[]]


@pytest.mark.asyncio
async def test_no_detector_model_makes_no_engine_call(engine: _Engine) -> None:
    det = RegionDetector(_profile(), model_name='')
    det.model_name = ''
    assert await det.detect_batch_multi(b'p', [(0, 0, 1, 1)]) == [[]]
    assert engine.calls == []


@pytest.mark.asyncio
async def test_a_letterbox_fill_of_three_greys_is_refused(engine: _Engine) -> None:
    det = RegionDetector(_profile(letterbox_fill=(114, 0, 0)))
    with pytest.raises(ValueError, match='one_grey'):
        await det.detect_batch_multi(b'p', [(0, 0, 1, 1)])


@pytest.mark.asyncio
async def test_an_answer_with_no_row_per_given_box_is_a_miss_and_is_logged(
    engine: _Engine, caplog: pytest.LogCaptureFixture
) -> None:
    """What the decoding stub once answered for a region plan (zero rows for one given box): the
    item reads as a miss, and the log line names the row counts."""
    engine.answer = _answer([], [], [])
    with caplog.at_level('WARNING', logger=module.logger.name):
        found = await RegionDetector(_profile()).detect_batch_multi(
            b'photo', [(0.2, 0.2, 0.6, 0.8)]
        )
    assert found == [[]]
    assert 'region_infer_wrong_rows: boxes=1 counts=[]' in caplog.text
