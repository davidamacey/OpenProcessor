"""``read_region_text`` in pair mode: one cut, two reads, one folded verdict."""

from __future__ import annotations

import dataclasses
import importlib
from typing import TYPE_CHECKING, Any, cast

import httpx
import pytest
from _region_profile_fixture import NEUTRAL_REGION_PROFILE

from src.config.library_plates import LIBRARY_PLATE_PROFILE
from src.services import engine_inference
from src.services.curation.item_cuts import ItemCuts
from src.services.detection import region_text_read
from src.services.detection.cascade_detect.ocr_recognizer import (
    OcrUnavailableError,
    PaddleOcrTextRecognizer,
)
from src.services.detection.region_text_read import (
    PairReading,
    read_region_text,
    resolve_text_fields,
)
from src.services.detection.region_text_rules import region_text_rules
from tests._engine_fake import FakeEngine, install, ocr_outputs
from tests._fake_args import fake_as
from tests._server_settings_fake import serve_models_off


if TYPE_CHECKING:
    from src.domain import frame_engine_wire as wire

READER = 'plate_reader'
PAIR = dataclasses.replace(
    NEUTRAL_REGION_PROFILE,
    text_reader='ocr',
    text_recognizer='pair',
    text_line_reader_model=READER,
    text_line_reader_version='1',
    text_confident_char_min=0.0,
    text_uppercase=True,
    text_charset='[A-Z0-9]',
    text_len_min=3,
    text_crop_margin=0.0,
)
REGION = (0.1, 0.1, 0.9, 0.9)


class _Cuts:
    """The one cut of the region: the bytes the engine is sent."""

    async def load(self, _boxes: Any) -> None:
        return None

    def jpeg(self, _box: Any) -> bytes:
        return b'a cut'


class _ModelServer:
    """The repository index the frame engine answers; ``index`` is changed by a test, ``asked`` counts reads."""

    def __init__(self) -> None:
        self.index: list[dict[str, str]] = [{'name': READER, 'version': '1', 'state': 'READY'}]
        self.asked = 0
        self.error: Exception | None = None

    async def get_repository_index(self) -> list[dict[str, str]]:
        self.asked += 1
        if self.error is not None:
            raise self.error
        return self.index


@pytest.fixture
def frame_engine(monkeypatch: pytest.MonkeyPatch) -> _ModelServer:
    fake = _ModelServer()
    monkeypatch.setattr('src.services.models.model_control.ModelControlService', lambda: fake)
    monkeypatch.setattr(region_text_read, '_installed', region_text_read._InstalledModels())
    return fake


class _PairEngine(FakeEngine):
    """The installed fake, with the two readers' canned answers the fixture sets."""

    answers: dict[str, Any]


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch, frame_engine: _ModelServer) -> _PairEngine:
    fake = cast('_PairEngine', install(monkeypatch))
    fake.answers = {'line': ocr_outputs(['AB123']), 'general': ocr_outputs(['AB123'])}
    original = fake.process

    async def process(pool: Any, photo: Any, plan: wire.EnginePlan, *args: Any, **kw: Any) -> Any:
        assert plan.ocr is not None
        fake.outputs = fake.answers['line' if plan.ocr.line_reader else 'general']
        return await original(pool, photo, plan, *args, **kw)

    monkeypatch.setattr('src.clients.frame_engine.process', process)
    return fake


def _plans(engine: FakeEngine) -> list[wire.EnginePlan]:
    return [plan for _p, plan, _b in engine.calls]


@pytest.mark.asyncio
async def test_a_pair_profile_reads_the_one_cut_with_the_line_reader_and_with_pp_ocr(
    engine: FakeEngine,
) -> None:
    reading = await read_region_text(
        PaddleOcrTextRecognizer(PAIR), fake_as(ItemCuts, _Cuts()), REGION, PAIR
    )

    assert isinstance(reading, PairReading)
    assert reading.line is not None
    assert reading.line.text == 'AB123'
    assert reading.ocr is not None
    assert reading.ocr.text == 'AB123'
    readers = [p.ocr.line_reader for p in _plans(engine) if p.ocr is not None]
    assert readers.count(None) == 1
    assert engine_inference.line_reader_spec(READER) in readers
    assert {b for _p, _plan, b in engine.calls} == {None}


@pytest.mark.asyncio
async def test_a_reader_that_is_not_installed_is_not_called_and_pp_ocr_reads_alone(
    engine: FakeEngine, frame_engine: _ModelServer
) -> None:
    frame_engine.index = [
        {
            'name': READER,
            'version': '1',
            'state': 'UNAVAILABLE',
            'reason': 'failed to load model.plan',
        }
    ]

    reading = await read_region_text(
        PaddleOcrTextRecognizer(PAIR), fake_as(ItemCuts, _Cuts()), REGION, PAIR
    )

    assert isinstance(reading, PairReading)
    assert reading.line is None
    assert reading.ocr is not None
    assert [p.ocr.line_reader for p in _plans(engine) if p.ocr is not None] == [None]


@pytest.mark.asyncio
async def test_the_repository_index_is_read_once_for_many_cuts(
    engine: FakeEngine, frame_engine: _ModelServer
) -> None:
    for _ in range(3):
        await read_region_text(
            PaddleOcrTextRecognizer(PAIR), fake_as(ItemCuts, _Cuts()), REGION, PAIR
        )

    assert frame_engine.asked == 1


@pytest.mark.asyncio
async def test_an_unreachable_frame_engine_is_an_outage_not_a_missing_reader(
    engine: FakeEngine, frame_engine: _ModelServer
) -> None:
    frame_engine.error = httpx.ConnectError('down')

    with pytest.raises(OcrUnavailableError):
        await read_region_text(
            PaddleOcrTextRecognizer(PAIR), fake_as(ItemCuts, _Cuts()), REGION, PAIR
        )
    assert [p for p in _plans(engine) if p.ocr is not None and p.ocr.line_reader] == []


@pytest.mark.asyncio
async def test_an_engine_that_cannot_read_is_an_outage_not_a_missing_reader(
    engine: FakeEngine,
) -> None:
    from src.core.exceptions import EngineUnavailableError

    engine.error = EngineUnavailableError('down')
    with pytest.raises(OcrUnavailableError):
        await read_region_text(
            PaddleOcrTextRecognizer(PAIR), fake_as(ItemCuts, _Cuts()), REGION, PAIR
        )


@pytest.mark.asyncio
async def test_a_single_reader_profile_still_returns_one_dominant_reading(
    engine: FakeEngine,
) -> None:
    profile = dataclasses.replace(PAIR, text_recognizer='ocr')

    reading = await read_region_text(
        PaddleOcrTextRecognizer(profile), fake_as(ItemCuts, _Cuts()), REGION, profile
    )

    assert not isinstance(reading, PairReading)
    assert reading is not None
    assert reading.text == 'AB123'
    assert len(engine.calls) == 1


@pytest.mark.asyncio
async def test_the_two_readings_fold_into_one_text_with_the_agreement(engine: _PairEngine) -> None:
    engine.answers['line'] = ocr_outputs(['AB123'])
    engine.answers['general'] = ocr_outputs(['ab-123'])
    reading = await read_region_text(
        PaddleOcrTextRecognizer(PAIR), fake_as(ItemCuts, _Cuts()), REGION, PAIR
    )

    agree = resolve_text_fields(PAIR, reading, rules=region_text_rules(PAIR))
    assert (agree['text'], agree['text_tier'], agree['text_agreement']) == (
        'AB123',
        'confident',
        'agree',
    )
    assert agree['text_reader'] == READER

    engine.answers['general'] = ocr_outputs(['AB128'])
    reading = await read_region_text(
        PaddleOcrTextRecognizer(PAIR), fake_as(ItemCuts, _Cuts()), REGION, PAIR
    )
    differ = resolve_text_fields(PAIR, reading, rules=region_text_rules(PAIR))
    assert (differ['text'], differ['text_tier'], differ['text_agreement']) == (
        'AB123',
        'partial',
        'disagree',
    )
    assert differ['text_ocr'] == 'AB128'


def test_a_pair_profile_with_no_cut_resolves_to_no_text() -> None:
    assert resolve_text_fields(PAIR, None, rules=region_text_rules(PAIR)) == {}


@pytest.mark.asyncio
async def test_a_reader_that_is_turned_off_is_not_called_and_pp_ocr_reads_alone(
    engine: FakeEngine,
) -> None:
    reading = await read_region_text(
        PaddleOcrTextRecognizer(PAIR), fake_as(ItemCuts, _Cuts()), REGION, PAIR, off={READER}
    )

    assert isinstance(reading, PairReading)
    assert reading.line is None
    assert reading.ocr is not None
    assert [p.ocr.line_reader for p in _plans(engine) if p.ocr is not None] == [None]


@pytest.mark.asyncio
@pytest.mark.parametrize('module', ['plate_pass', 'video.video_plates'])
async def test_a_plate_passs_plan_reads_without_a_reader_that_is_off(
    module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    passes = importlib.import_module(f'src.services.library.{module}')
    analysers: list[dict[str, Any]] = []

    async def analyser(_session: Any, **kwargs: Any) -> int:
        analysers.append(kwargs['params'])
        return len(analysers)

    async def installed(_model: str) -> bool:
        return True

    monkeypatch.setattr(passes, 'get_or_create_analyser', analyser)
    monkeypatch.setattr(region_text_read, 'model_installed', installed)
    serve_models_off(monkeypatch, READER)

    plan = await passes.make_plan(None, LIBRARY_PLATE_PROFILE)

    assert plan.off == {READER}
    params = analysers[-1]
    assert params.get('read', params)['readers']['line'] is None
