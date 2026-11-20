"""A photo is stored whole or not at all, and the same bytes again answer ``duplicate`` (plan 13a,
lane L0; on the record since lane S1a-ii).

The photo row, its items, their vectors, the pending marks and the ``crop.created`` events are one
transaction of the record (``commit_group``), so there is no half-stored photo to complete: a
failed commit leaves nothing and the retry stores the photo whole. The record is the in-memory one
of ``_record_fake``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _content_fake import offline_file
from sqlalchemy.exc import IntegrityError

from curation.ingest_fakes import _jpeg_bytes, _make_service, adopted_context
from src.domain.content_ref import imohash_hex
from src.services.curation import ingest_index
from src.services.curation.item_doc import DetectedItem
from src.services.near_duplicates.content_key import content_image_id


if TYPE_CHECKING:
    from _record_fake import Record


pytestmark = pytest.mark.usefixtures('offline_photos')

TWO_BOXES = [(0.05, 0.05, 0.4, 0.4, 0.9, 1), (0.5, 0.5, 0.9, 0.9, 0.9, 1)]
PATH = '/library/photo.jpg'


def _image_id(data: bytes) -> str:
    return content_image_id(imohash_hex(data))


@pytest.mark.asyncio
async def test_a_stored_photo_is_a_duplicate_and_writes_nothing(record_rows: Record) -> None:
    svc, _os, _ = _make_service(detections=TWO_BOXES)
    data = _jpeg_bytes(seed=7)
    first = await svc.ingest_one(offline_file(data), PATH)
    written = (dict(record_rows.items), list(record_rows.events), list(record_rows.calls))

    again = await svc.ingest_one(offline_file(data), '/elsewhere/copy.jpg')

    assert first.status == 'success'
    assert (again.status, again.image_id) == ('duplicate', _image_id(data))
    assert again.image_path == '/elsewhere/copy.jpg'  # what the request named, never a stored key
    assert (record_rows.items, record_rows.events, record_rows.calls) == written


@pytest.mark.asyncio
async def test_a_failed_commit_stores_nothing_and_the_retry_stores_the_photo_whole(
    record_rows: Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc, _os, _ = _make_service(detections=TWO_BOXES)
    data = _jpeg_bytes(seed=8)
    real = record_rows.attach
    left = [1]

    async def attach_fails_once(*args: Any, **kwargs: Any) -> Any:
        if left[0]:
            left[0] -= 1
            raise IntegrityError('INSERT INTO items', {}, Exception('refused'))
        return await real(*args, **kwargs)

    monkeypatch.setattr(ingest_index, 'attach', attach_fails_once)

    failed = await svc.ingest_one(offline_file(data), PATH)
    assert (failed.status, failed.error_kind) == ('failed', 'bulk_index')
    # the fake keeps what a rolled-back transaction would drop; the photo row went before attach
    record_rows.photos.clear()
    record_rows.photo_keys.clear()
    record_rows.events.clear()

    retried = await svc.ingest_one(offline_file(data), PATH)

    assert retried.status == 'success'
    assert retried.crops_created == 2
    assert len(record_rows.item_ids_of(_image_id(data))) == 2
    assert len(record_rows.events) == 2


@pytest.mark.asyncio
async def test_a_re_detected_or_imported_image_attaches_to_the_stored_photo(
    record_rows: Record,
) -> None:
    """``adopt_existing`` (a dataset import, a reprocess) resolves the file to the stored photo; the
    objects attach to it and no photo row is written."""
    svc, _os, _ = _make_service(detections=TWO_BOXES)
    data = _jpeg_bytes(seed=12)
    await svc.ingest_one(offline_file(data), PATH)
    image_id = _image_id(data)
    before = len(record_rows.items)
    record_rows.calls.clear()
    item = DetectedItem((40.0, 40.0, 90.0, 90.0), 0.9, class_name='widget')
    item.box_detector, item.box_detector_version = 'primary_end2end', '1'

    ctx = await adopted_context(svc, offline_file(data), PATH, 'reprocess', [item])

    assert ctx.created is False
    assert ctx.image_id == image_id
    outcome = await svc.index_items(ctx, [item])
    assert outcome.result.status == 'success'
    assert ('insert_photos', []) in record_rows.calls
    assert len(record_rows.items) == before + 1
    assert len(record_rows.photos) == 1
