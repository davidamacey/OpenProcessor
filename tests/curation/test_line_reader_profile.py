"""The region profile's ``text_recognizer`` choice and the line reader it sends to the engine."""

from __future__ import annotations

import dataclasses
import importlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _region_profile_fixture import NEUTRAL_REGION_PROFILE

from src.config.detection_profile import TEXT_RECOGNIZERS, DetectionProfile
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.text_consensus import Reader
from src.routers.curation import _region_profile_schema as schema
from src.routers.curation._region_profile_models import RegionProfileBody
from src.routers.curation.config_vocabulary import CHOICE_SOURCES
from src.services import engine_inference
from src.services.config_store.profile_field_checks import _check_text_mode
from src.services.config_store.profile_validation import validate_profile
from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer
from src.services.detection.region_text import ocr_reader
from tests._engine_fake import HEIGHT, WIDTH, FakeEngine, install


PICTURE = b'a stored region file'
READER = 'plate_reader'
LINE_READER_PROFILE = dataclasses.replace(
    NEUTRAL_REGION_PROFILE,
    text_recognizer='line_reader',
    text_line_reader_model=READER,
    text_line_reader_version='1',
)


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> FakeEngine:
    fake = install(monkeypatch)
    fake.outputs = {
        engine_out.OCR_QUADS: np.asarray([[0, 0, WIDTH, 0, WIDTH, HEIGHT, 0, HEIGHT]], np.float32),
        engine_out.OCR_TEXTS: np.array([b'AB12'], dtype=object),
        engine_out.OCR_SCORES: np.asarray([0.9], np.float32),
        engine_out.OCR_CHAR_MIN: np.asarray([0.8], np.float32),
        engine_out.OCR_DET_SCORES: np.asarray([1.0], np.float32),
        engine_out.OCR_OVERFLOW: np.zeros(1, np.int32),
    }
    return fake


# ------------------------------------------------------------------------- the profile


def test_a_profile_reads_with_the_detector_and_recogniser_unless_it_says_otherwise() -> None:
    profile = DetectionProfile(name='region')
    assert (profile.text_recognizer, profile.text_line_reader_model) == ('ocr', '')
    assert profile.text_line_reader_version == ''
    assert TEXT_RECOGNIZERS == ('ocr', 'line_reader', 'pair')
    body = RegionProfileBody.model_validate({'ocr_rec_model': 'paddleocr_rec_trt_uint8'})
    assert (body.text_recognizer, body.text_line_reader_model) == ('ocr', '')


def _issues(profile: DetectionProfile) -> list[tuple[str, str, str | None]]:
    """The text-mode issues but the VLM one, which depends on the environment."""
    return [
        (i.code, i.severity, i.field)
        for i in _check_text_mode(profile)
        if i.code != 'vlm_not_configured'
    ]


def test_the_line_reader_is_refused_without_its_model_and_version() -> None:
    bare = dataclasses.replace(NEUTRAL_REGION_PROFILE, text_recognizer='line_reader')
    assert set(_issues(bare)) == {
        ('profile_field_range', 'error', 'text_line_reader_model'),
        ('profile_field_range', 'error', 'text_line_reader_version'),
    }
    assert _issues(LINE_READER_PROFILE) == []


def test_an_unknown_recogniser_and_unused_reader_fields_are_named() -> None:
    odd = dataclasses.replace(NEUTRAL_REGION_PROFILE, text_recognizer='line')
    assert _issues(odd) == [('profile_field_range', 'error', 'text_recognizer')]
    unused = dataclasses.replace(NEUTRAL_REGION_PROFILE, text_line_reader_model=READER)
    assert _issues(unused) == [('text_fields_ignored', 'warning', None)]
    assert _issues(NEUTRAL_REGION_PROFILE) == []


def test_the_schema_serves_the_choices_from_the_vocabulary() -> None:
    rows = {r.field: r for r in schema.build_region_profile_schema().fields}
    assert rows['text_recognizer'].choices_from == 'text_recognizers'
    assert rows['text_line_reader_model'].choices_from == 'ocr_line_reader_models'
    assert rows['text_line_reader_version'].choices_from is None
    for source in ('text_recognizers', 'ocr_line_reader_models'):
        assert source in CHOICE_SOURCES


# --------------------------------------------------------------- what the engine is sent


@pytest.mark.asyncio
async def test_a_region_cut_is_read_with_the_detector_unless_the_profile_picks_the_reader(
    engine: FakeEngine,
) -> None:
    await PaddleOcrTextRecognizer(NEUTRAL_REGION_PROFILE).read_region_lines(PICTURE, min_height=56)
    plan = engine.calls[-1][1]
    assert plan.ocr is not None
    assert plan.ocr.line_reader is None
    assert engine_inference.plan_models(plan) == (plan.ocr.detector, plan.ocr.recogniser)


@pytest.mark.asyncio
async def test_a_line_reader_profile_sends_the_reader_and_gets_one_line_back(
    engine: FakeEngine,
) -> None:
    lines = await PaddleOcrTextRecognizer(LINE_READER_PROFILE).read_region_lines(
        PICTURE, min_height=56
    )
    plan = engine.calls[-1][1]
    assert plan.ocr is not None
    assert plan.ocr.line_reader == engine_inference.line_reader_spec(READER)
    assert engine_inference.plan_models(plan) == (READER,)
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan
    assert [(ln.text, ln.box) for ln in lines] == [('AB12', (0.0, 0.0, 1.0, 1.0))]
    assert lines[0].score == pytest.approx(0.9)
    assert lines[0].char_min == pytest.approx(0.8)


@pytest.mark.asyncio
async def test_the_item_crop_read_ignores_the_choice(engine: FakeEngine) -> None:
    await PaddleOcrTextRecognizer(LINE_READER_PROFILE).read_lines(PICTURE)
    plan = engine.calls[-1][1]
    assert plan.ocr is not None
    assert plan.ocr.line_reader is None


@pytest.mark.asyncio
async def test_a_line_reader_profile_without_a_model_is_refused_not_guessed(
    engine: FakeEngine,
) -> None:
    profile = dataclasses.replace(LINE_READER_PROFILE, text_line_reader_model='')
    with pytest.raises(ValueError, match='text_line_reader_model'):
        await PaddleOcrTextRecognizer(profile).read_region_lines(PICTURE, min_height=56)
    assert engine.calls == []


# ------------------------------------------------------------- the export script's copy


def test_the_export_script_expects_what_the_plan_carries() -> None:
    export_dir = str(Path(__file__).resolve().parents[2] / 'export')
    sys.path.insert(0, export_dir)
    try:
        exp: Any = importlib.import_module('plate_reader_source')
        sources: Any = importlib.import_module('model_sources')
    finally:
        sys.path.remove(export_dir)
    spec = engine_inference.line_reader_spec(engine_inference.LINE_READER_MODEL)
    want = exp.EXPECTED_CONFIG
    assert (want['img_height'], want['img_width']) == (spec.height, spec.width)
    assert (want['alphabet'], want['pad_char']) == (spec.alphabet, spec.pad_char)
    assert any(spec.model in recipe.models for recipe in sources.RECIPES)


# ------------------------------------------------------- who is named as the reader of a reading


def test_a_reading_is_credited_to_the_model_that_read_it() -> None:
    assert ocr_reader(NEUTRAL_REGION_PROFILE) == Reader(
        NEUTRAL_REGION_PROFILE.ocr_rec_model, NEUTRAL_REGION_PROFILE.ocr_rec_version
    )
    assert ocr_reader(LINE_READER_PROFILE) == Reader(READER, '1')


# ------------------------------------------------ the profile names a model that is present


def _index(*names_and_states: tuple[str, str]) -> Any:
    async def index() -> list[dict[str, Any]]:
        return [{'name': n, 'state': st, 'version': '1'} for n, st in names_and_states]

    return index


def _profile_body(**over: Any) -> dict[str, Any]:
    raw = dataclasses.asdict(dataclasses.replace(LINE_READER_PROFILE, text_reader='ocr'))
    raw.pop('name')
    for key, value in raw.items():
        if isinstance(value, (frozenset, tuple)):
            raw[key] = sorted(value) if isinstance(value, frozenset) else list(value)
    return {**raw, **over}


async def _validate(index: Any, *, for_activation: bool = False) -> Any:
    return await validate_profile(
        None, _profile_body(), get_repository_index=index, for_activation=for_activation
    )


@pytest.mark.asyncio
async def test_a_line_reader_profile_is_refused_when_its_model_is_not_in_the_repository() -> None:
    report = await _validate(_index(('paddleocr_det_trt_uint8', 'READY')))
    errors = [e for e in report.errors if e.code == 'ocr_model_not_found']
    assert [(e.field, READER in e.message) for e in errors] == [('text_line_reader_model', True)]


@pytest.mark.asyncio
async def test_a_line_reader_profile_needs_no_detector_or_recogniser() -> None:
    report = await _validate(_index((READER, 'READY')), for_activation=True)
    assert [e for e in report.errors if e.code.startswith('ocr_model_')] == []


@pytest.mark.asyncio
async def test_a_line_reader_whose_load_failed_blocks_activation() -> None:
    report = await _validate(_index((READER, 'UNAVAILABLE')), for_activation=True)
    errors = [e for e in report.errors if e.code == 'ocr_model_not_ready']
    assert [e.field for e in errors] == ['text_line_reader_model']
