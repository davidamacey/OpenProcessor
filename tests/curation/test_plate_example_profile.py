"""The shipped plate example profile: it names shipped models, passes the field checks, reads as a pair."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from src.routers.curation._region_profile_models import RegionProfileBody
from src.services.config_store.profile_field_checks import (
    _check_ranges,
    _check_recogniser,
    _check_text_mode,
    _check_vote,
)
from src.services.config_store.profile_validation import _decode, validate_profile


ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = json.loads((ROOT / 'examples/region_profiles/license_plate.json').read_text())
BODY = {k: v for k, v in EXAMPLE.items() if k != 'name' and not k.startswith('_')}
SHIPPED = {p.parent.name for p in (ROOT / 'models').glob('*/config.pbtxt')}


def test_example_names_the_shipped_detector_and_reads_as_a_pair() -> None:
    assert BODY['detector_model'] == 'identity_text_detector'
    assert BODY['text_recognizer'] == 'pair'
    assert BODY['text_line_reader_model'] == 'identity_text_reader'
    assert BODY['text_reader'] == 'ocr'
    assert BODY['text_vote_method'] == 'off'
    assert BODY['text_confident_char_min'] == 0.0
    for key in ('detector_model', 'text_line_reader_model', 'ocr_rec_model'):
        assert BODY[key] in SHIPPED, key


def test_example_passes_the_profile_field_checks() -> None:
    profile = RegionProfileBody.model_validate(BODY)
    assert profile.text_recognizer == 'pair'
    issues = []
    decoded, decode_issues = _decode(EXAMPLE['name'], BODY)
    assert decoded is not None
    assert not decode_issues
    for check in (_check_ranges, _check_recogniser, _check_vote, _check_text_mode):
        issues += [i for i in check(decoded) if i.code != 'vlm_not_configured']
    assert [i for i in issues if i.severity == 'error'] == []
    assert [i.code for i in issues if i.code == 'text_fields_ignored'] == []


def _index(*, reader: bool) -> Any:
    names = ['identity_text_detector', 'paddleocr_det_trt_uint8', 'paddleocr_rec_trt_uint8']
    rows = [{'name': n, 'state': 'READY', 'version': '1'} for n in names]
    if reader:
        rows.append({'name': 'identity_text_reader', 'state': 'READY', 'version': '1'})

    async def index() -> list[dict[str, Any]]:
        return rows

    return index


async def _config(name: str) -> dict[str, Any]:
    return {
        'input': [{'name': 'x', 'data_type': 'TYPE_UINT8'}],
        'output': [{'name': 'output0', 'dims': [300, 6]}],
    }


def _activate(*, reader: bool) -> Any:
    return asyncio.run(
        validate_profile(
            None,
            BODY,
            get_repository_index=_index(reader=reader),
            get_model_config=_config,
            for_activation=True,
        )
    )


def test_example_activates_without_the_plate_reader_and_says_reader_missing() -> None:
    report = _activate(reader=False)
    assert [e.code for e in report.errors if e.code.startswith(('ocr_', 'reader_'))] == []
    assert [w.code for w in report.warnings if w.code == 'reader_missing'] == ['reader_missing']


def test_example_with_the_plate_reader_has_no_reader_warning() -> None:
    report = _activate(reader=True)
    assert not [w for w in report.warnings if w.code == 'reader_missing']
