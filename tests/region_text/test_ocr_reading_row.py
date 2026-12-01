"""One builder makes the ``box_texts`` row of an OCR reading, for the worker and the re-read job.

Canary text only: 12 characters, one of them outside ``[A-Z0-9]``.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.curation.worker.bulk_writer import _box_texts
from src.domain.region_boxes import RegionBox
from src.domain.region_text import ocr_reading_row


RUN = uuid.uuid4()
CANARY = 'CANARY-AAA01'
_TASK: Any = SimpleNamespace(vlm_identity=None)


def _row(**over: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        'text': CANARY,
        'text_raw': 'canary aaa01',
        'text_frame': CANARY,
        'confidence': 0.91,
        'conf_char_min': 0.62,
        'tier': 'partial',
        'reader': 'line_reader_x',
        'reader_version': '3',
        'run_id': RUN,
    }
    return ocr_reading_row(**{**args, **over})


def test_the_row_has_the_keys_the_worker_always_wrote() -> None:
    assert _row() == {
        'reader': 'ocr',
        'text': CANARY,
        'invalid': None,
        'text_raw': 'canary aaa01',
        'text_frame': CANARY,
        'confidence': 0.91,
        'conf_char_min': 0.62,
        'tier': 'partial',
        'run_id': RUN,
        'analyser': ('text_reader', 'line_reader_x', '3'),
    }


def test_the_run_may_be_unset_and_the_numbers_may_be_missing() -> None:
    row = _row(run_id=None, confidence=None, conf_char_min=None, tier='none', text_raw=None)
    assert (row['run_id'], row['confidence'], row['conf_char_min'], row['tier']) == (
        None,
        None,
        None,
        'none',
    )
    assert row['text_raw'] is None


def _box(**over: Any) -> RegionBox:
    fields: dict[str, Any] = {
        'box_id': 'b1',
        'bbox_norm': (0.1, 0.1, 0.5, 0.5),
        'state': 'accepted',
        'text': CANARY,
        'text_ocr': CANARY,
        'text_raw': 'canary aaa01',
        'text_frame': CANARY,
        'text_source': 'ocr',
        'text_confidence': 0.91,
        'text_conf_char_min': 0.62,
        'text_tier': 'partial',
        'text_reader': 'line_reader_x',
        'text_reader_version': '3',
    }
    return RegionBox(**{**fields, **over})


def test_the_worker_row_of_a_chosen_ocr_reading_is_the_builders() -> None:
    [row] = _box_texts(_box(), _TASK, RUN)
    assert row == _row()


def test_the_worker_row_of_an_ocr_reading_a_vlm_out_ranked_has_no_chosen_fields() -> None:
    box = _box(text_source='vlm', text_vlm='OTHER', text='OTHER')
    [row, _vlm] = _box_texts(box, _TASK, RUN)
    assert row == _row(text_raw=None, text_frame=None, confidence=None, conf_char_min=None)


@pytest.mark.parametrize('reader', ['paddle_rec', 'line_reader_x'])
def test_the_analyser_names_the_reader_and_its_version(reader: str) -> None:
    assert _row(reader=reader, reader_version='9')['analyser'] == ('text_reader', reader, '9')
