"""The worker's item-crop OCR lines reach the record in the region write's transaction (15b section 8).

The lines a pass read are handed to ``text_search.replace_item_lines`` with the OCR reader's analyser;
an item whose read failed (no item-text fields) keeps the lines it had. The database half (the copy is
found by fragment and by word) is ``tests/db/test_text_search_writers.py``.
"""

from __future__ import annotations

import pytest

from curation.record_stand_in import RecordStandIn
from scripts.curation.worker import bulk_writer
from scripts.curation.worker.region_text_stage import item_text_fields
from src.config import get_region_fields
from src.services.detection.region_text import OcrLine

from .test_region_writer_record import _nothing, _task


def _record(monkeypatch: pytest.MonkeyPatch, crops: tuple[str, ...]) -> RecordStandIn:
    F = get_region_fields()
    record = RecordStandIn({c: {F.status: 'pending_detection'} for c in crops})
    record.install(monkeypatch)
    monkeypatch.setattr(bulk_writer, '_publish_region_events', _nothing)
    monkeypatch.setattr(bulk_writer, '_current_config_stamp', lambda: ('plates', 4, None))
    return record


def _line(text: str, score: float = 0.9) -> OcrLine:
    return OcrLine(text=text, score=score, box=(0.1, 0.1, 0.5, 0.2))


@pytest.mark.asyncio
async def test_the_item_crop_lines_are_written_with_the_ocr_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _record(monkeypatch, ('a', 'b'))
    read, failed = _task(), _task()
    read.crop_id, failed.crop_id = 'a', 'b'
    for t in (read, failed):
        t.update_doc = {get_region_fields().status: 'detected'}
    read.item_text_update = item_text_fields(
        [_line('PART-42'), _line('faint', 0.1)], min_confidence=0.5
    )
    failed.item_text_update = item_text_fields(None, min_confidence=0.5)

    assert await bulk_writer._bulk_update_one_project([read, failed]) == (2, 0)

    assert record.calls.count('item_lines') == 1
    assert set(record.item_lines) == {'a'}
    reader, lines = record.item_lines['a']
    assert reader == ('text_reader', 'ocr', '1')
    assert [ln['text'] for ln in lines] == ['PART-42']


@pytest.mark.asyncio
async def test_a_read_with_no_line_left_still_replaces_the_items_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A crop read again that now shows no text clears what it showed before."""
    record = _record(monkeypatch, ('a',))
    task = _task()
    task.crop_id = 'a'
    task.update_doc = {get_region_fields().status: 'detected'}
    task.item_text_update = item_text_fields([_line('faint', 0.1)], min_confidence=0.5)

    await bulk_writer._bulk_update_one_project([task])

    assert record.item_lines['a'][1] == []
