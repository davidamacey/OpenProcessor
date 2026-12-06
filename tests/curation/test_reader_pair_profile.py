"""The ``pair`` text recognizer: two readers on one cut, and a profile that still activates without one."""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Any

import pytest
from _region_profile_fixture import NEUTRAL_REGION_PROFILE

from src.config.detection_profile import TEXT_RECOGNIZERS, DetectionProfile
from src.routers.curation._region_profile_models import RegionProfileBody
from src.routers.curation.config_vocabulary import _build_text_recognizers
from src.services.config_store.profile_field_checks import _check_text_mode
from src.services.config_store.profile_validation import validate_profile
from src.services.detection.region_text import ocr_reader, pair_readers


READER = 'identity_text_reader'
PAIR = dataclasses.replace(
    NEUTRAL_REGION_PROFILE,
    text_reader='ocr',
    text_recognizer='pair',
    text_line_reader_model=READER,
    text_line_reader_version='1',
    text_confident_char_min=0.0,
)


def _issues(profile: DetectionProfile) -> list[tuple[str, str, str | None]]:
    return [
        (i.code, i.severity, i.field)
        for i in _check_text_mode(profile)
        if i.code != 'vlm_not_configured'
    ]


def test_pair_is_a_recognizer_and_the_body_takes_it() -> None:
    assert TEXT_RECOGNIZERS == ('ocr', 'line_reader', 'pair')
    body = RegionProfileBody.model_validate({'text_recognizer': 'pair'})
    assert body.text_recognizer == 'pair'
    entries = {e.id: e for e in _build_text_recognizers()}
    assert entries['pair'].needs_line_reader_model
    assert entries['pair'].label != entries['line_reader'].label


def test_pair_needs_the_reader_model_and_version_and_a_plain_ocr_text_reader() -> None:
    bare = dataclasses.replace(PAIR, text_line_reader_model='', text_line_reader_version='')
    assert set(_issues(bare)) == {
        ('profile_field_range', 'error', 'text_line_reader_model'),
        ('profile_field_range', 'error', 'text_line_reader_version'),
    }
    assert _issues(PAIR) == []
    with_vlm = dataclasses.replace(PAIR, text_reader='both')
    assert ('profile_field_range', 'error', 'text_reader') in _issues(with_vlm)


def test_the_confident_cut_has_no_effect_under_pair_and_says_so() -> None:
    cut = dataclasses.replace(PAIR, text_confident_char_min=0.7)
    assert _issues(cut) == [('text_fields_ignored', 'warning', None)]


def test_the_pair_names_each_reader_by_its_model_and_version() -> None:
    line, ocr = pair_readers(PAIR)
    assert (line.name, line.version) == (READER, '1')
    assert (ocr.name, ocr.version) == (PAIR.ocr_rec_model, PAIR.ocr_rec_version)
    assert (ocr_reader(PAIR).name, ocr_reader(PAIR).version) == (ocr.name, ocr.version)


# ------------------------------------------------------------------ the profile status


def _body(profile: DetectionProfile) -> dict[str, Any]:
    raw = dataclasses.asdict(profile)
    raw.pop('name')
    for key, value in raw.items():
        if isinstance(value, frozenset):
            raw[key] = sorted(value)
        elif isinstance(value, tuple):
            raw[key] = list(value)
    return raw


def _index(*, reader: str | None) -> Any:
    rows = [
        {'name': 'region_detector_test', 'state': 'READY', 'version': '1'},
        {'name': 'paddleocr_det_trt_uint8', 'state': 'READY', 'version': '1'},
        {'name': 'paddleocr_rec_trt_uint8', 'state': 'READY', 'version': '1'},
    ]
    if reader is not None:
        rows.append({'name': READER, 'state': reader, 'version': '1'})

    async def index() -> list[dict[str, Any]]:
        return rows

    return index


async def _config(name: str) -> dict[str, Any]:
    return {
        'input': [{'name': 'x', 'data_type': 'TYPE_UINT8'}],
        'output': [{'name': 'output0', 'dims': [300, 6]}],
    }


def _validate(profile: DetectionProfile, index: Any, *, activate: bool) -> Any:
    return asyncio.run(
        validate_profile(
            None,
            _body(profile),
            get_repository_index=index,
            get_model_config=_config,
            for_activation=activate,
        )
    )


def test_pair_activates_without_the_reader_and_the_status_says_reader_missing() -> None:
    report = _validate(PAIR, _index(reader=None), activate=True)
    assert [e.code for e in report.errors if e.code.startswith(('ocr_', 'reader_'))] == []
    missing = [w for w in report.warnings if w.code == 'reader_missing']
    assert len(missing) == 1
    assert missing[0].field == 'text_line_reader_model'


def test_an_unbuilt_reader_that_triton_lists_as_unavailable_is_missing_too() -> None:
    report = _validate(PAIR, _index(reader='UNAVAILABLE'), activate=True)
    assert not report.errors
    assert [w.code for w in report.warnings if w.code == 'reader_missing'] == ['reader_missing']


def test_pair_with_the_reader_ready_has_no_status_warning() -> None:
    report = _validate(PAIR, _index(reader='READY'), activate=True)
    assert not report.errors
    assert not [w for w in report.warnings if w.code == 'reader_missing']


def test_pair_still_fails_closed_when_ocr_is_missing() -> None:
    async def only_reader() -> list[dict[str, Any]]:
        return [
            {'name': 'region_detector_test', 'state': 'READY', 'version': '1'},
            {'name': READER, 'state': 'READY', 'version': '1'},
        ]

    report = _validate(PAIR, only_reader, activate=True)
    assert {e.code for e in report.errors} == {'ocr_model_not_found'}


def test_the_line_reader_recognizer_still_fails_closed_without_its_model() -> None:
    line = dataclasses.replace(PAIR, text_recognizer='line_reader')
    report = _validate(line, _index(reader=None), activate=True)
    assert [e.code for e in report.errors] == ['ocr_model_not_found']
    assert not [w for w in report.warnings if w.code == 'reader_missing']


@pytest.mark.parametrize('state', ['UNAVAILABLE', 'READY'])
def test_a_save_never_errors_on_a_missing_reader(state: str) -> None:
    report = _validate(PAIR, _index(reader=state), activate=False)
    assert not report.errors
