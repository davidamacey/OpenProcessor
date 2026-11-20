"""The box vectors of a worker pass land on the box ids the write minted, and only for accepted boxes.

``bulk_writer._store_vectors`` keys the pass's vectors (made for the task's own boxes) onto the ids that
``prepare_region_write`` gave the stored boxes, through ``box_keys_of_items`` and ``replace_box_vectors``.
The space refusal is in ``test_region_writer_record.py``; the SQL is in ``tests/db/test_region_writes.py``.
"""

from __future__ import annotations

import pytest

from curation.record_stand_in import RecordStandIn
from scripts.curation.worker import bulk_writer
from src.config import RegionStatus, get_region_fields
from src.domain.region_boxes import RegionBox

from .test_region_writer_record import CROP, _nothing, _task


FIRST = (0.1, 0.1, 0.3, 0.4)
ELSEWHERE = (0.6, 0.6, 0.8, 0.9)


def _record(monkeypatch: pytest.MonkeyPatch, **seed: object) -> RecordStandIn:
    record = RecordStandIn({CROP: {get_region_fields().status: 'pending_detection', **seed}})
    record.install(monkeypatch)
    monkeypatch.setattr(bulk_writer, '_publish_region_events', _nothing)
    monkeypatch.setattr(bulk_writer, '_current_config_stamp', lambda: ('plates', 4, None))
    return record


@pytest.mark.asyncio
async def test_vectors_follow_the_minted_ids_and_only_accepted_boxes_get_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _record(monkeypatch)
    accepted = RegionBox('new0', FIRST, 'accepted')
    rejected = RegionBox('new1', ELSEWHERE, 'rejected')
    later = RegionBox('new2', (0.4, 0.4, 0.5, 0.5), 'accepted')
    task = _task(
        pending_boxes=[accepted, rejected, later], pending_empty_status=RegionStatus.NO_REGION_BOX
    )
    task.box_vectors = {'new0': [1.0], 'new1': [2.0], 'new2': [3.0]}

    await bulk_writer._bulk_update_one_project([task])

    assert record.vectors == [(CROP, 'b1', [1.0]), (CROP, 'b3', [3.0])]


@pytest.mark.asyncio
@pytest.mark.parametrize('state', ['proposed', 'rejected'])
async def test_a_box_the_pass_did_not_accept_gets_no_vector(
    monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    record = _record(monkeypatch)
    task = _task(
        pending_boxes=[RegionBox('new0', FIRST, state)],
        pending_empty_status=RegionStatus.NO_REGION_BOX,
    )
    task.box_vectors = {'new0': [1.0]}

    await bulk_writer._bulk_update_one_project([task])

    assert record.vectors == []
    assert 'replace' not in record.calls


@pytest.mark.asyncio
async def test_a_box_that_moved_away_does_not_keep_the_old_boxs_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    F = get_region_fields()
    record = _record(
        monkeypatch,
        **{
            F.boxes: [{'box_id': 'b1', 'bbox_norm': list(FIRST), 'state': 'proposed'}],
            F.box_seq: 1,
        },
    )
    assert [b['box_id'] for b in record.stored_boxes(CROP)] == ['b1']
    # A new pass finds its box elsewhere: no overlap, so it gets a new id, and the vector is its own.
    task = _task(
        pending_boxes=[RegionBox('new0', ELSEWHERE, 'accepted')],
        pending_empty_status=RegionStatus.NO_REGION_BOX,
    )
    task.box_vectors = {'new0': [7.0]}

    await bulk_writer._bulk_update_one_project([task])

    assert record.vectors == [(CROP, 'b2', [7.0])]
