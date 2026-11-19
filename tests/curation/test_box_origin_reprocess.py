"""The ``detect`` scope pairs a detection with a stored item of the same detector only, and never
deletes as stale an item of a detector the run did not use (``INTERFACE.md`` section 8)."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import pytest

from curation.reprocess_fixtures import docs, images_index
from curation.test_reprocess_detect import D1, _factory, _req, _world
from src.services.curation import reprocess_detect
from src.services.curation.engine_detect import FileDetection
from src.services.curation.item_doc import DetectedItem
from src.services.curation.reprocess import apply_reprocess
from src.services.detection.geometry import crop_id


if TYPE_CHECKING:
    from pathlib import Path

    from _record_fake import Record

pytestmark = pytest.mark.usefixtures('photo_front')

MAIN = ('primary_end2end', '1')
LATER = ('car-det', '2')


def _origin(doc: dict[str, Any], origin: tuple[str, str]) -> None:
    doc.update(box_detector=origin[0], box_detector_version=origin[1])


@pytest.mark.asyncio
async def test_an_item_of_a_detector_outside_the_runs_list_is_not_deleted_as_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: Any, record_rows: Record
) -> None:
    fake, triton, service, image_id, (cid,) = await _world(
        tmp_path, monkeypatch, [D1], photo_front, record_rows
    )
    _origin(docs(fake)[cid], ('trained-model', '7'))
    triton.detections = []
    resp = await apply_reprocess(fake, _req(image_id), service_factory=_factory(service))
    assert resp.scopes[0].detail['removed'] == 0
    assert list(docs(fake)) == [cid]


@pytest.mark.asyncio
async def test_an_item_of_the_main_detector_that_found_nothing_is_still_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: Any, record_rows: Record
) -> None:
    fake, triton, service, image_id, (cid,) = await _world(
        tmp_path, monkeypatch, [D1], photo_front, record_rows
    )
    _origin(docs(fake)[cid], MAIN)
    triton.detections = []
    resp = await apply_reprocess(fake, _req(image_id), service_factory=_factory(service))
    assert resp.scopes[0].detail['removed'] == 1
    assert not docs(fake)


@pytest.mark.asyncio
async def test_a_redetect_with_two_detectors_refreshes_both_items_and_deletes_neither(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: Any, record_rows: Record
) -> None:
    fake, _triton, service, image_id, (main_id,) = await _world(
        tmp_path, monkeypatch, [D1], photo_front, record_rows
    )
    main = docs(fake)[main_id]
    _origin(main, MAIN)
    later_id = crop_id(image_id, main['bbox_norm'], detector=f'{LATER[0]}@{LATER[1]}')
    docs(fake)[later_id] = {**main, 'crop_id': later_id}
    _origin(docs(fake)[later_id], LATER)
    service.later_profiles = (
        dataclasses.replace(service.profile, detector_model=LATER[0], detector_version=LATER[1]),
    )
    image = fake.docs(images_index())[image_id]
    w, h = image['width'], image['height']
    x1, y1, x2, y2 = main['bbox_norm']
    items = [
        DetectedItem(
            (x1 * w, y1 * h, x2 * w, y2 * h),
            0.9,
            class_id=0,
            class_name='gadget',
            box_detector=name,
            box_detector_version=version,
            det_source=source,
        )
        for source, (name, version) in enumerate((MAIN, LATER))
    ]

    async def detect(_service: Any, _file: Any) -> FileDetection:
        return FileDetection(items, [], 0, w, h, 'test')

    monkeypatch.setattr(reprocess_detect, 'detect_file', detect)
    written = len(record_rows.detections)
    resp = await apply_reprocess(fake, _req(image_id), service_factory=_factory(service))
    detail = resp.scopes[0].detail
    assert (detail['refreshed'], detail['removed'], detail['created']) == (2, 0, 0)
    assert sorted(docs(fake)) == sorted([main_id, later_id])
    assert {d['crop_id'] for d in record_rows.detections[written:]} == {main_id, later_id}
