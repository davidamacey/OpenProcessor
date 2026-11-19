"""Batched Triton inference and the crop-created events of the ingest service."""

from __future__ import annotations

from typing import Any

import pytest
from _content_fake import offline_file, offline_files
from _record_fake import Record
from sqlalchemy.exc import SQLAlchemyError

from curation.ingest_fakes import _jpeg_bytes, _make_service, adopted_context
from src.domain.content_ref import imohash_hex
from src.services.curation import ingest_index
from src.services.curation.item_doc import DetectedItem
from src.services.near_duplicates.content_key import content_image_id


pytestmark = pytest.mark.usefixtures('offline_photos')


class TestEngineCalls:
    """The frame engine takes one photo per call (it batches inside); a request's photos are as
    many calls, and the output is the same as for a photo ingested alone."""

    @pytest.mark.asyncio
    async def test_each_photo_is_one_engine_call(self) -> None:
        svc, _, _ = _make_service(batch_limit=8)
        images = [_jpeg_bytes(seed=s) for s in range(5)]
        paths = [f'/tmp/b{s}.jpg' for s in range(5)]

        result = await svc.ingest_batch(offline_files(images), paths)

        assert result.summary.successful == 5
        assert len(svc.frame_engine.calls) == 5
        assert len({c['key'] for c in svc.frame_engine.calls}) == 5

    @pytest.mark.asyncio
    async def test_batch_skips_duplicates_before_inference(self, record_rows: Record) -> None:
        """Duplicates never reach the detector: only the new photos are staged."""
        dup = _jpeg_bytes(seed=200)
        svc, _, _ = _make_service(batch_limit=8)
        await svc.ingest_one(offline_file(dup), '/tmp/first.jpg')
        asked = len(svc.frame_engine.calls)
        images = [dup, _jpeg_bytes(seed=201), _jpeg_bytes(seed=202)]
        paths = ['/tmp/dup.jpg', '/tmp/d1.jpg', '/tmp/d2.jpg']

        result = await svc.ingest_batch(offline_files(images), paths)

        assert result.summary.duplicates == 1
        assert result.summary.successful == 2
        assert len(svc.frame_engine.calls) - asked == 2
        assert len(record_rows.photos) == 3

    @pytest.mark.asyncio
    async def test_batch_output_matches_per_image_output(
        self, record_rows: Record, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A request's flow and a photo ingested alone write the same rows."""
        images = [_jpeg_bytes(seed=300 + s) for s in range(3)]
        paths = [f'/tmp/e{s}.jpg' for s in range(3)]

        svc_batch, _, _ = _make_service()
        await svc_batch.ingest_batch(offline_files(images), paths)
        batch = record_rows

        single = Record()
        single.install(monkeypatch)
        svc_single, _, _ = _make_service()
        for data, path in zip(images, paths, strict=True):
            await svc_single.ingest_one(offline_file(data), path, source='batch')

        def _comparable(record: Record) -> list[dict[str, Any]]:
            skip = {'photo_key', 'analyser_id'}
            rows = [{k: v for k, v in d.items() if k not in skip} for d in record.detections]
            return sorted(rows, key=lambda d: d['crop_id'])

        assert len(batch.detections) == 3
        assert _comparable(batch) == _comparable(single)
        assert sorted(batch.photos) == sorted(single.photos)
        assert {i: p.source for i, p in batch.photos.items()} == {
            i: p.source for i, p in single.photos.items()
        }

    @pytest.mark.asyncio
    async def test_an_engine_branch_that_fails_for_one_photo_fails_that_photo_only(
        self, record_rows: Record
    ) -> None:
        svc, _os, _ = _make_service(batch_limit=8)
        engine = svc.frame_engine
        real_infer = engine.infer
        calls = [0]

        async def infer(*args: Any, **kwargs: Any) -> Any:
            calls[0] += 1
            engine.failed_branch = 'detect' if calls[0] == 2 else None
            return await real_infer(*args, **kwargs)

        engine.infer = infer
        images = [_jpeg_bytes(seed=400 + s) for s in range(3)]
        result = await svc.ingest_batch(offline_files(images), [f'/tmp/f{s}.jpg' for s in range(3)])

        assert sorted(r.status for r in result.results) == ['failed', 'success', 'success']
        assert [r.error_kind for r in result.results if r.status == 'failed'] == ['detector_infer']
        assert len(record_rows.items) == 2


class TestCropCreatedEvents:
    """N2: ingest publishes ``crop.created`` for every item it newly writes, as rows of the same
    transaction as the item (so a failed write publishes nothing)."""

    @pytest.mark.asyncio
    async def test_ingest_one_publishes_crop_created_per_new_item(
        self, record_rows: Record
    ) -> None:
        svc, _os, _ = _make_service(
            detections=[(0.05, 0.05, 0.4, 0.4, 0.9, 1), (0.5, 0.5, 0.9, 0.9, 0.9, 1)]
        )
        result = await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/photo.jpg')
        assert result.crops_created == 2

        assert len(record_rows.items) == 2
        assert sorted(record_rows.events) == sorted(
            (crop_id, result.image_id) for crop_id in record_rows.items
        )

    @pytest.mark.asyncio
    async def test_reingest_update_is_not_announced_as_created(self, record_rows: Record) -> None:
        data = _jpeg_bytes()
        svc, _os, _ = _make_service()
        await svc.ingest_one(offline_file(data), '/tmp/photo.jpg')
        [stored] = record_rows.detections
        x1, y1, x2, y2 = stored['bbox']
        item = DetectedItem((x1 * 400, y1 * 300, x2 * 400, y2 * 300), 0.9, class_name='widget')
        item.box_detector, item.box_detector_version = 'primary_end2end', '1'
        record_rows.events.clear()

        ctx = await adopted_context(svc, offline_file(data), '/tmp/photo.jpg', 'reprocess', [item])
        result = (await svc.index_items(ctx, [item])).result

        assert result.crops_updated == 1
        assert record_rows.events == []

    @pytest.mark.asyncio
    async def test_failed_write_publishes_nothing(
        self, record_rows: Record, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        svc, _os, _ = _make_service()

        async def broken(*_a: Any, **_k: Any) -> Any:
            raise SQLAlchemyError('database down')

        monkeypatch.setattr(ingest_index, 'attach', broken)
        result = await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/photo.jpg')
        assert result.status == 'failed'
        assert record_rows.events == []

    @pytest.mark.asyncio
    async def test_batch_ingest_publishes_for_every_image(self, record_rows: Record) -> None:
        svc, _os, _ = _make_service()
        images = [_jpeg_bytes(seed=700 + s) for s in range(3)]
        paths = [f'/tmp/ev{s}.jpg' for s in range(3)]
        result = await svc.ingest_batch(offline_files(images), paths)
        assert result.summary.successful == 3

        assert sorted(crop for crop, _image in record_rows.events) == sorted(record_rows.items)
        assert {image for _crop, image in record_rows.events} == {
            content_image_id(imohash_hex(d)) for d in images
        }
