"""PP-OCRv6 swap (D-82): the dictionary, class count, model files and export script agree."""

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DICT = ROOT / 'models/paddleocr_rec_trt_uint8/ppocrv6_dict.txt'
# CTCLabelDecode adds a blank at the front and a space at the end of the dictionary.
OCRV6_CLASSES = 18708 + 2


def test_dictionary_matches_model_class_count() -> None:
    assert len(DICT.read_text(encoding='utf-8').split('\n')) - 1 + 2 == OCRV6_CLASSES


def test_old_dictionary_is_gone() -> None:
    assert not (ROOT / 'models/paddleocr_rec_trt_uint8/ppocrv5_dict.txt').exists()


def test_export_script_class_count() -> None:
    text = (ROOT / 'export/export_paddleocr_rec.py').read_text(encoding='utf-8')
    assert re.search(rf'^NUM_CHARS = {OCRV6_CLASSES}\b', text, re.M)


def test_onnx_names_are_ocrv6() -> None:
    text = (ROOT / 'export/install_weights.py').read_text(encoding='utf-8')
    assert "'ppocrv6_rec_medium'" in text
    assert "'ppocrv6_det_medium'" in text
    assert '_v5_mobile' not in text
