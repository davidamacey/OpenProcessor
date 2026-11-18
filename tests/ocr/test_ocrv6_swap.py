"""PP-OCRv6 swap (D-82): the dictionary, class count, model files and export script agree."""

from __future__ import annotations

import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
DICT = ROOT / 'models/paddleocr_rec_trt/ppocrv6_dict.txt'
# CTCLabelDecode adds a blank at the front and a space at the end of the dictionary.
OCRV6_CLASSES = 18708 + 2
CLASS_COUNT_FILES = [
    'models/paddleocr_rec_trt/config.pbtxt',
    'scripts/lib/config_models.sh',
    'scripts/lib/paddleocr_config.sh',
]


def test_dictionary_matches_model_class_count() -> None:
    assert len(DICT.read_text(encoding='utf-8').split('\n')) - 1 + 2 == OCRV6_CLASSES


def test_old_dictionary_is_gone() -> None:
    assert not (ROOT / 'models/paddleocr_rec_trt/ppocrv5_dict.txt').exists()


@pytest.mark.parametrize('rel', CLASS_COUNT_FILES)
def test_config_declares_ocrv6_class_count(rel: str) -> None:
    text = (ROOT / rel).read_text(encoding='utf-8')
    assert f'dims: [ -1, {OCRV6_CLASSES} ]' in text
    assert '18385' not in text


def test_export_script_class_count() -> None:
    text = (ROOT / 'export/export_paddleocr_rec.py').read_text(encoding='utf-8')
    assert re.search(rf'^NUM_CHARS = {OCRV6_CLASSES}\b', text, re.M)


@pytest.mark.parametrize(
    'rel',
    ['scripts/lib/model_groups.sh', 'tests/installer/test_engine_stamps.py'],
)
def test_onnx_names_are_ocrv6(rel: str) -> None:
    text = (ROOT / rel).read_text(encoding='utf-8')
    assert 'ppocrv6_rec_small.onnx' in text
    assert 'ppocrv6_det_small.onnx' in text
    assert '_v5_mobile' not in text
