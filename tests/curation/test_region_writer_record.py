"""The detection worker's region writer on the record (15a section 7, T3, step 2 of lane S4a).

One call order, written once: lock the items, drop a stale result, ``prepare_region_write``, ``apply``,
``box_keys_of_items``, ``replace_box_vectors``. The database parts are covered by
``tests/db/test_region_writes.py``; here every repository call goes to the record stand-in.
"""

from __future__ import annotations

from typing import Any

import pytest

from curation.record_stand_in import RecordStandIn
from scripts.curation.worker import bulk_writer
from scripts.curation.worker.state import _ItemTask
from src.config import RegionStatus, get_region_fields
from src.domain.embedding_spaces import EmbeddingSpaceError
from src.domain.region_boxes import RegionBox
from src.services.curation.assist.slot_write import RunMeta
from src.services.curation.vlm_rows import assist_answer_row, combined_opinion
from src.services.labeling.vlm_models import VlmCombinedReply


CROP = '11111111-1111-1111-1111-111111111111'
BOX = (0.1, 0.1, 0.5, 0.5)


def _task(**kw: Any) -> _ItemTask:
    kw.setdefault('region_status', 'pending_detection')
    return _ItemTask(
        crop_id=CROP,
        image_path='/x.jpg',
        item_bbox_norm=(0.0, 0.0, 1.0, 1.0),
        class_name='car',
        **kw,
    )


def _accepted(box_id: str = 'new0') -> RegionBox:
    return RegionBox(
        box_id=box_id, bbox_norm=BOX, state='accepted', score=0.9, text='AB12', text_ocr='AB12',
        text_source='ocr', text_raw='ab-12', text_confidence=0.8, text_reader='ppocr',
    )  # fmt: skip


async def _nothing(*_a: Any, **_k: Any) -> int:
    return 0


def _record(monkeypatch: pytest.MonkeyPatch, *, status: str) -> RecordStandIn:
    """One stored item at ``status``, every repository call the writer makes going to the stand-in."""
    record = RecordStandIn({CROP: {get_region_fields().status: status, 'class_name': 'car'}})
    record.install(monkeypatch)
    monkeypatch.setattr(bulk_writer, '_publish_region_events', _nothing)
    monkeypatch.setattr(bulk_writer, '_current_config_stamp', lambda: ('plates', 4, None))
    return record


@pytest.mark.asyncio
async def test_the_writer_runs_the_record_calls_in_one_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _record(monkeypatch, status='pending_detection')
    task = _task(pending_boxes=[_accepted()], pending_empty_status=RegionStatus.NO_REGION_BOX)
    task.update_doc = {'region_status': 'detected'}
    task.box_vectors = {'new0': [0.1, 0.2]}

    written, skipped = await bulk_writer._bulk_update_one_project([task])

    assert (written, skipped) == (1, 0)
    assert record.calls == ['lock', 'status', 'prepare', 'apply', 'box_keys', 'replace']
    assert record.vectors == [(CROP, 'b1', [0.1, 0.2])]
    (write,) = record.writes
    assert write.status == 'detected'
    assert write.result['item_key'] == 1
    (reading,) = record.prepared[0].boxes[0].texts
    assert reading['reader'] == 'ocr'
    assert reading['text'] == 'AB12'


@pytest.mark.asyncio
async def test_a_result_for_a_status_the_item_left_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _record(monkeypatch, status='detected')
    task = _task(pending_boxes=[_accepted()], pending_empty_status=RegionStatus.NO_REGION_BOX)

    written, skipped = await bulk_writer._bulk_update_one_project([task])

    assert (written, skipped) == (0, 1)
    assert 'prepare' not in record.calls
    assert record.writes == []


@pytest.mark.asyncio
async def test_a_status_only_task_replaces_no_box(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _record(monkeypatch, status='pending_detection')
    task = _task()
    task.update_doc = {'region_status': 'detection_failed', 'region_reason': 'image_unavailable'}

    written, _ = await bulk_writer._bulk_update_one_project([task])

    assert written == 1
    assert record.prepared == []
    (write,) = record.writes
    assert (write.status, write.result['reason']) == ('detection_failed', 'image_unavailable')


def test_a_reverification_keeps_the_stored_boxes_it_did_not_judge() -> None:
    stored = [
        RegionBox('b1', BOX, 'proposed'),
        RegionBox('b2', (0.6, 0.6, 0.9, 0.9), 'proposed'),
    ]
    judged = RegionBox('b1', BOX, 'accepted')
    task = _task(stored_boxes=stored, pending_boxes=[judged], reverify=True)
    assert [(b.box_id, b.state) for b in bulk_writer._final_boxes(task)] == [
        ('b2', 'proposed'),
        ('b1', 'accepted'),
    ]
    fresh = _task(stored_boxes=stored, pending_boxes=[judged])
    assert [b.box_id for b in bulk_writer._final_boxes(fresh)] == ['b1']


def test_a_vlm_answer_without_a_class_is_an_empty_opinion() -> None:
    reply = VlmCombinedReply(img_id='c', class_id=-1)
    opinion = combined_opinion(reply, ['car'], {'car': 1})
    assert opinion is not None
    assert (opinion['outcome'], opinion['class_name'], opinion['empty_reason']) == (
        'empty',
        None,
        'no_match',
    )
    assert combined_opinion(reply, None, {}) is None


@pytest.mark.asyncio
async def test_a_box_space_of_another_encoder_stores_no_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _record(monkeypatch, status='pending_detection')

    async def refuse(*_a: Any) -> None:
        raise EmbeddingSpaceError('older_encoder_image', 'the box space is another encoder')

    monkeypatch.setattr(bulk_writer, 'require_encoder_for', refuse)
    task = _task(pending_boxes=[_accepted()], pending_empty_status=RegionStatus.NO_REGION_BOX)
    task.box_vectors = {'new0': [0.1]}

    written, _ = await bulk_writer._bulk_update_one_project([task])

    assert written == 1
    assert 'replace' not in record.calls
    assert record.vectors == []


@pytest.mark.asyncio
async def test_a_combined_assist_answer_is_written_with_the_runs_analyser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meta = RunMeta(
        run_id='00000000-0000-4000-8000-0000000000aa',
        created_at='2026-11-20T10:00:00+00:00',
        vlm_endpoint='ep',
        vlm_model='qwen',
        prompt_pack='pack',
        prompt_pack_revision=2,
    )
    record = _record(monkeypatch, status='pending_detection')
    task = _task(pending_boxes=[_accepted()], pending_empty_status=RegionStatus.NO_REGION_BOX)
    task.assist_meta = meta
    task.assist_row = assist_answer_row(
        meta, class_name='car', class_confidence='high', attributes={}
    )
    written, _ = await bulk_writer._bulk_update_one_project([task])
    assert written == 1
    (row,) = record.writes_of(CROP)[0].table('assist_answers')
    assert row['class_name'] == 'car'
    assert ('assist', 'qwen', '1') in record.analysers.values()
