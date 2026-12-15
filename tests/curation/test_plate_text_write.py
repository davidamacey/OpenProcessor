"""A reading of plate text is stored through the mode hook, with its tier and its run.

The worker's region writer on the record stand-in (``tests/curation/record_stand_in.py``): the rows it
hands to ``apply`` are the rows the record would hold. Readings are synthetic: 12 characters.
"""

from __future__ import annotations

import dataclasses
import uuid
from typing import Any

import pytest
from _region_profile_fixture import NEUTRAL_REGION_PROFILE

from scripts.curation.worker import bulk_writer
from src.config import RegionStatus
from src.domain.region_boxes import RegionBox

from .test_region_writer_record import _record, _task


READING = 'QW3RT7YU1OP9'
MARKED = dataclasses.replace(NEUTRAL_REGION_PROFILE, plate_text=True)
BOX = (0.1, 0.1, 0.5, 0.5)


def _read(**over: Any) -> RegionBox:
    fields: dict[str, Any] = {
        'box_id': 'new0', 'bbox_norm': BOX, 'state': 'accepted', 'score': 0.9, 'text': READING,
        'text_ocr': READING, 'text_source': 'ocr', 'text_raw': READING, 'text_confidence': 0.8,
        'text_reader': 'ppocr', 'text_conf_char_min': 0.8, 'text_tier': 'partial',
    }  # fmt: skip
    return RegionBox(**(fields | over))


async def _write(record: Any, box: RegionBox) -> list[dict[str, Any]]:
    task = _task(pending_boxes=[box], pending_empty_status=RegionStatus.DETECTED)
    task.update_doc = {'region_status': 'detected'}
    assert await bulk_writer._bulk_update_one_project([task]) == (1, 0)
    (write,) = record.writes
    return write.boxes[0]['texts']


@pytest.mark.asyncio
async def test_a_reading_is_stored_with_its_tier_and_the_run_that_read_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _record(monkeypatch, status='pending_detection')
    record.profile, record.text_mode = MARKED, 'raw'

    (reading,) = await _write(record, _read(text_tier='confident'))

    assert (reading['reader'], reading['tier']) == ('ocr', 'confident')
    assert reading['run_id'] == record.pass_id
    assert record.passes == [{'boxes_read': 1, 'confident': 1, 'partial': 0, 'none': 0}]


@pytest.mark.asyncio
async def test_a_reading_the_box_does_not_show_has_no_confident_tier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _record(monkeypatch, status='pending_detection')
    record.profile, record.text_mode = MARKED, 'raw'
    box = _read(
        text_source='vlm', text_ocr=READING, text_vlm='QW3RT7YU1OP8', text_tier='partial',
        text_conf_char_min=None,
    )  # fmt: skip

    rows = {r['reader']: r for r in await _write(record, box)}

    assert (rows['ocr']['tier'], rows['vlm']['tier']) == ('partial', 'partial')


@pytest.mark.asyncio
async def test_nothing_is_stored_while_the_mode_is_off_for_plate_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _record(monkeypatch, status='pending_detection')
    record.profile, record.text_mode = MARKED, 'off'

    assert await _write(record, _read()) == []
    assert record.passes == []


@pytest.mark.asyncio
async def test_a_profile_that_is_not_plate_text_is_stored_whatever_the_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _record(monkeypatch, status='pending_detection')
    record.profile, record.text_mode = NEUTRAL_REGION_PROFILE, 'off'

    (reading,) = await _write(record, _read())

    assert reading['tier'] == 'partial'
    assert isinstance(reading['run_id'], uuid.UUID)


@pytest.mark.asyncio
async def test_no_pass_is_recorded_when_no_box_was_read(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _record(monkeypatch, status='pending_detection')
    record.profile, record.text_mode = MARKED, 'raw'
    empty = _read(text=None, text_ocr=None, text_source=None, text_tier=None)

    assert await _write(record, empty) == []
    assert record.passes == []
