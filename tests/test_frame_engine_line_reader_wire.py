"""The ``ocr`` branch's optional line reader on the plan wire (``OcrSpec.line_reader``): Python's
codec and the models a plan calls. The native parser is held to the same texts by the plan cases
(``scripts/codegen/frame_engine_plan_cases.py``)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.domain import frame_engine_wire as wire
from src.domain.frame_engine_line_reader import LineReaderSpec
from src.services import engine_inference


OCR = {
    'detector': 'ocr_det',
    'recogniser': 'ocr_rec',
    'batch': 16,
    'max_lines': 128,
    'det_side': 960,
}
READER: dict[str, Any] = {
    'model': 'line_reader',
    'height': 64,
    'width': 128,
    'alphabet': '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_',
    'pad_char': '_',
}


def _text(ocr: dict[str, Any]) -> str:
    return json.dumps({'version': 1, 'branches': ['ocr'], 'crops': 'none', 'ocr': ocr})


def test_a_line_reader_parses_and_round_trips() -> None:
    plan = wire.parse_plan(_text({**OCR, 'line_reader': READER}), has_boxes=False)
    assert plan.ocr is not None
    assert plan.ocr.line_reader == LineReaderSpec('line_reader', 64, 128, READER['alphabet'], '_')
    assert json.loads(plan.to_json())['ocr']['line_reader'] == READER
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan


def test_a_plan_without_a_line_reader_is_unchanged() -> None:
    plan = wire.parse_plan(_text(OCR), has_boxes=False)
    assert plan.ocr is not None
    assert plan.ocr.line_reader is None
    assert 'line_reader' not in json.loads(plan.to_json())['ocr']


@pytest.mark.parametrize(
    ('change', 'detail'),
    [
        ({'pad_char': '-'}, 'ocr.line_reader.pad_char'),
        ({'pad_char': '__'}, 'ocr.line_reader.pad_char'),
        ({'alphabet': 'AAB_'}, 'ocr.line_reader.alphabet'),
        ({'alphabet': '_'}, 'ocr.line_reader.alphabet'),
        ({'width': 513}, 'ocr.line_reader.width'),
        ({'height': 7}, 'ocr.line_reader.height'),
        ({'model': ''}, 'ocr.line_reader.model'),
        ({'colour': 'rgb'}, 'ocr.line_reader.colour'),
    ],
)
def test_a_bad_line_reader_is_refused_by_field(change: dict[str, Any], detail: str) -> None:
    with pytest.raises(wire.EnginePlanError) as err:
        wire.parse_plan(_text({**OCR, 'line_reader': {**READER, **change}}), has_boxes=False)
    assert err.value.detail == detail


def test_a_missing_line_reader_field_is_named() -> None:
    reader = {k: v for k, v in READER.items() if k != 'alphabet'}
    with pytest.raises(wire.EnginePlanError) as err:
        wire.parse_plan(_text({**OCR, 'line_reader': reader}), has_boxes=False)
    assert (err.value.fault, err.value.detail) == ('missing_field', 'ocr.line_reader.alphabet')


def test_a_line_reader_plan_calls_only_the_reader() -> None:
    plain = wire.parse_plan(_text(OCR), has_boxes=False)
    reading = wire.parse_plan(_text({**OCR, 'line_reader': READER}), has_boxes=False)
    assert engine_inference.plan_models(plain) == ('ocr_det', 'ocr_rec')
    assert engine_inference.plan_models(reading) == ('line_reader',)
