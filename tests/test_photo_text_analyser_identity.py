"""An analyser row is named by the hash of its parameters, so a plan that does not use the line
reader must hash as it did before ``OcrSpec`` gained the field."""

from __future__ import annotations

import dataclasses

from src.db.repos.analysers import config_sha256, photo_text_params
from src.services import engine_inference


BASE_FIELDS = (
    'detector',
    'recogniser',
    'batch',
    'max_lines',
    'det_side',
    'det_limit',
    'det_max_side',
    'det_antialias',
    'thresh',
    'box_thresh',
    'unclip_ratio',
    'taps',
)


def test_todays_plan_keeps_the_analyser_it_had() -> None:
    spec = engine_inference.ocr_spec()
    before = {name: getattr(spec, name) for name in BASE_FIELDS}
    assert photo_text_params(spec) == before
    assert config_sha256(photo_text_params(spec)) == config_sha256(before)


def test_a_line_reader_plan_is_a_different_analyser() -> None:
    plain = engine_inference.ocr_spec()
    reading = dataclasses.replace(plain, line_reader=engine_inference.line_reader_spec('reader'))
    assert photo_text_params(reading)['line_reader']['model'] == 'reader'
    assert config_sha256(photo_text_params(reading)) != config_sha256(photo_text_params(plain))
