"""One builder makes the ``box_texts`` row of an OCR reading, for the worker and the re-read job.

Canary text only: 12 characters, one of them outside ``[A-Z0-9]``.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.curation.worker import bulk_writer
from scripts.curation.worker.bulk_writer import _box_texts
from src.config import DetectionProfile
from src.db.repos.fold_load import BoxReading
from src.domain.region_boxes import RegionBox
from src.domain.region_text import ocr_reading_row
from src.services.detection.region_text_rules import region_text_rules
from src.services.record.context import build_text_consensus


RUN = uuid.uuid4()
CANARY = 'CANARY-AAA01'
_TASK: Any = SimpleNamespace(vlm_identity=None)


def _row(**over: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        'row_reader': 'ocr',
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


@pytest.mark.parametrize('row_reader', ['ocr', 'line_reader'])
def test_the_row_is_stored_under_the_reader_that_read_it(row_reader: str) -> None:
    assert _row(row_reader=row_reader)['reader'] == row_reader


# ------------------------------------------------- a pair profile stores both readers' rows


LINE = ('text_reader', 'line_model', '2')
PP_OCR = ('text_reader', 'rec_model', '7')
PAIR = DetectionProfile(
    name='pair',
    text_reader='ocr',
    text_recognizer='pair',
    text_line_reader_model='line_model',
    text_line_reader_version='2',
    ocr_rec_model='rec_model',
    ocr_rec_version='7',
)


def _pair_box(text: str = CANARY, ocr: str | None = CANARY, **over: Any) -> RegionBox:
    return _box(
        text=text,
        text_ocr=ocr,
        text_source='line_reader',
        text_reader='line_model',
        text_reader_version='2',
        text_tier='confident' if text == ocr else 'partial',
        **over,
    )


def _consensus_of(rows: list[dict[str, Any]]) -> Any:
    readings = [
        BoxReading(
            r['reader'], r['analyser'][1], r['analyser'][2], r['text'], r['text_raw'],
            r['text_frame'], None, r['confidence'], r['conf_char_min'], None, None, tier=r['tier'],
        )
        for r in rows
    ]  # fmt: skip
    return build_text_consensus(PAIR, region_text_rules(PAIR))(readings)


def test_a_pair_box_writes_one_row_per_reader_with_its_own_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bulk_writer, 'get_active_region_profile', lambda: PAIR)

    rows = {r['reader']: r for r in _box_texts(_pair_box(), _TASK, RUN)}

    assert set(rows) == {'line_reader', 'ocr'}
    assert rows['line_reader']['analyser'] == LINE
    assert rows['line_reader']['text'] == CANARY
    assert (rows['line_reader']['confidence'], rows['line_reader']['conf_char_min']) == (0.91, 0.62)
    assert rows['ocr']['analyser'] == PP_OCR
    assert rows['ocr']['text'] == CANARY
    assert (rows['ocr']['text_raw'], rows['ocr']['confidence']) == (None, None)
    assert {r['run_id'] for r in rows.values()} == {RUN}


def test_two_stored_rows_that_agree_fold_to_agree(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bulk_writer, 'get_active_region_profile', lambda: PAIR)

    got = _consensus_of(_box_texts(_pair_box(), _TASK, RUN))

    assert (got.choice, got.disagreement, got.tier, got.source) == (
        'readers_agree',
        False,
        'confident',
        'line_reader',
    )


def test_two_stored_rows_that_differ_fold_to_disagree(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bulk_writer, 'get_active_region_profile', lambda: PAIR)

    got = _consensus_of(_box_texts(_pair_box(text='CANARY-AAA01', ocr='CANARY-AAA07'), _TASK, RUN))

    assert (got.text, got.choice, got.disagreement, got.tier) == (
        'CANARY-AAA01',
        'readers_disagree',
        True,
        'partial',
    )


def test_a_pair_box_only_pp_ocr_read_is_one_ocr_row_as_a_single_reader_writes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bulk_writer, 'get_active_region_profile', lambda: PAIR)
    box = _box(text_reader='rec_model', text_reader_version='7')

    [row] = _box_texts(box, _TASK, RUN)

    assert row['reader'] == 'ocr'
    assert row['analyser'] == PP_OCR
    assert _consensus_of([row]).choice == 'ocr_only'


def test_a_single_reader_profile_writes_exactly_what_it_wrote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    single = DetectionProfile(name='t', text_reader='ocr')
    monkeypatch.setattr(bulk_writer, 'get_active_region_profile', lambda: single)

    [row] = _box_texts(_box(), _TASK, RUN)

    assert row == _row()
