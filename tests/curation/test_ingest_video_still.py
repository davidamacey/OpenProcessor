"""The boxes of a video's kept still as items of the photo that was landed from it (plan 13 section 4.10, card VC7).

A still is a stored photo whose objects the video engine and the pose model already found, so ``index_items`` takes
them the way it takes the open-vocabulary pass's: the box origin is the library's own analyser (shared by every
project, named by id), the class is the target's by name as the detector's machine label, and key points, mask outline
and track number reach the detection row. A box of a finder the call does not name is refused, and a re-send replaces
the still's earlier items.

No GPU: the fakes of ``tests/curation/ingest_fakes.py`` and the record fake store the rows the ingest hands to
``attach``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _content_fake import offline_file

from curation.ingest_fakes import _jpeg_bytes, _make_service, adopted_context
from src.domain.ingest_class_sources import DETECTOR_CLASS_SOURCE
from src.services.curation import ingest_rerun
from src.services.curation.ingest_index import index_items
from src.services.curation.ingest_objects import VideoStillOrigin
from src.services.curation.ingest_rerun import Replaces, delete_replaced
from src.services.curation.item_doc import DetectedItem
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from _record_fake import Record

OBJECTS = 'video_objects_sweep'
POSE = 'pose_sweep'
ORIGIN = VideoStillOrigin({(OBJECTS, None): 71, (POSE, None): 72})


def _item(
    name: str, finder: str, box: tuple[float, float, float, float], **extra: Any
) -> DetectedItem:
    return DetectedItem(
        box,
        0.9,
        class_id=1,
        class_name=name,
        class_source=DETECTOR_CLASS_SOURCE,
        detector_class_name=name,
        detector_class_id=1,
        detector_confidence=0.9,
        box_detector=finder,
        class_detector=finder,
        det_source=1 if finder == POSE else 0,
        extra_fields=dict(extra),
    )


async def _index(items: list[DetectedItem], *, origin: VideoStillOrigin | None = ORIGIN) -> Any:
    svc, _ = _make_service(detections=[])
    ctx = await adopted_context(
        svc, offline_file(_jpeg_bytes(seed=61)), '/x/still.jpg', 'upload', items
    )
    return await index_items(svc, ctx, items, video_still=origin)


@pytest.mark.asyncio
@pytest.mark.usefixtures('offline_photos')
async def test_each_box_is_an_item_with_its_finders_analyser_and_the_fields_of_its_source(
    record_rows: Record,
) -> None:
    items = [
        _item('widget', OBJECTS, (40.0, 40.0, 150.0, 150.0), track_no=3),
        _item('widget', POSE, (60.0, 60.0, 200.0, 220.0), keypoints=[0.4, 0.3, 0.9]),
        _item(
            'widget',
            OBJECTS,
            (210.0, 20.0, 300.0, 120.0),
            mask_polygon=[[0.5, 0.1], [0.7, 0.1], [0.6, 0.4]],
        ),
    ]
    outcome = await _index(items)
    assert outcome.result.status == 'success'
    rows = sorted(record_rows.detections, key=lambda d: d['bbox'][0])
    assert [d['analyser_id'] for d in rows] == [71, 72, 71]
    assert [d['track_no'] for d in rows] == [3, None, None]
    assert rows[1]['keypoints'] == pytest.approx([0.4, 0.3, 0.9])
    assert rows[2]['mask_polygon'] == pytest.approx([0.5, 0.1, 0.7, 0.1, 0.6, 0.4])
    assert rows[0]['mask_polygon'] is None
    assert all(d['class_name'] == 'widget' for d in rows)


@pytest.mark.asyncio
@pytest.mark.usefixtures('offline_photos')
async def test_the_class_is_the_detectors_machine_opinion_by_name_and_never_validated(
    record_rows: Record,
) -> None:
    await _index([_item('widget', OBJECTS, (40.0, 40.0, 150.0, 150.0))])
    (opinions,) = record_rows.opinions.values()
    assert [(o['source'], o['class_name'], o['outcome']) for o in opinions] == [
        ('adopted_detector', 'widget', 'matched')
    ]
    assert opinions[0]['op_id'] is not None  # the table's check asks every such row for one


@pytest.mark.asyncio
@pytest.mark.usefixtures('offline_photos')
async def test_a_box_of_a_finder_the_call_does_not_name_is_refused_and_nothing_is_written(
    record_rows: Record,
) -> None:
    outcome = await _index([_item('widget', 'someone_else', (40.0, 40.0, 150.0, 150.0))])
    assert outcome.result.status == 'failed'
    assert record_rows.detections == []
    unnamed = await _index([_item('widget', OBJECTS, (40.0, 40.0, 150.0, 150.0))], origin=None)
    assert unnamed.result.status == 'failed'
    assert record_rows.detections == []


@pytest.mark.asyncio
async def test_a_resend_replaces_the_detections_of_the_origins_analysers_and_of_the_object_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deleted: list[tuple[list[int], list[int]]] = []

    async def of_kind(_s: Any, kind: str) -> list[int]:
        assert kind == 'video_objects'
        return [70, 71]

    async def delete_detections(
        _s: Any, photo_keys: Any, analyser_ids: Any, *, keep_prompts: Any = ()
    ) -> int:
        deleted.append((list(photo_keys), list(analyser_ids)))
        return 0

    monkeypatch.setattr(ingest_rerun, 'analyser_ids_of_kind', of_kind)
    monkeypatch.setattr(ingest_rerun, 'delete_detections', delete_detections)
    await delete_replaced(
        fake_session(),
        [],
        {Replaces(video_still=(71, 72)): [5, 6], Replaces(): [9]},
    )
    assert deleted == [([5, 6], [70, 71, 72]), ([9], [])]
