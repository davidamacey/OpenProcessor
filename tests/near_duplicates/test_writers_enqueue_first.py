"""A writer marks its members pending before the OpenSearch write it describes."""

from __future__ import annotations

from typing import Any

import pytest


async def _always(_crop_id: str, _doc: dict[str, Any]) -> bool:
    return True


@pytest.mark.asyncio
async def test_the_region_worker_marks_changed_boxes_before_its_bulk_write(
    pending_calls: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from curation.record_stand_in import RecordStandIn

    from scripts.curation.worker import bulk_writer
    from scripts.curation.worker.state import _ItemTask
    from src.config.region_state import RegionStatus

    pending = {'region_status': 'pending_detection'}
    record = RecordStandIn({'moved': pending, 'status': pending})
    record.install(monkeypatch)
    monkeypatch.setattr(bulk_writer, '_current_config_stamp', lambda: (None, None, None))
    seen_at_enqueue: list[list[str]] = []

    async def enqueue(kind: str, ids: list[str], reason: str) -> None:
        seen_at_enqueue.append(list(record.calls))
        await pending_calls.enqueue_pending_bound(kind, ids, reason)

    monkeypatch.setattr(bulk_writer.near_dup_pending, 'enqueue_pending_bound', enqueue)

    def task(crop_id: str, **kw: Any) -> _ItemTask:
        return _ItemTask(
            crop_id=crop_id,
            storage_key='/x.jpg',
            item_bbox_norm=(0.0, 0.0, 1.0, 1.0),
            region_status='pending_detection',
            class_name='car',
            **kw,
        )

    boxes = task(
        'moved',
        update_doc={'region_status': 'detected'},
        pending_boxes=[],
        pending_empty_status=RegionStatus.NO_REGION_BOX,
    )
    status_only = task('status', update_doc={'region_status': 'detected'})
    await bulk_writer._bulk_update_one_project([boxes, status_only])

    # Marked before any record call (lock, apply), not after.
    assert seen_at_enqueue == [[]]
    assert 'apply' in record.calls
    assert pending_calls.calls == [('item', ['moved'], 'boxes_changed')]
