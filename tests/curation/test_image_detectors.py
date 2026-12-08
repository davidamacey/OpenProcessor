"""A photo lists its detectors, from the boxes it draws.

The detector of an object is its box-origin pair, never the one that set the class: a person or the
VLM relabelling an object does not move it to another detector (the record serves the pair from the
analyser of the item's box, ``record_box_views``)."""

from __future__ import annotations

from src.schemas.curation.images import BoxView
from src.services.curation.image_boxes import detectors_of


def _box(crop_id: str, detector: str | None = None, version: str | None = None) -> BoxView:
    return BoxView(
        crop_id=crop_id,
        kind='item',
        bbox_norm=(0.1, 0.1, 0.5, 0.5),
        label='x',
        row_name='x',
        label_kind='class',
        tone='machine',
        detector=detector,
        detector_version=version,
    )


def _detectors(*boxes: BoxView) -> list[dict[str, object]]:
    return [d.model_dump() for d in detectors_of(boxes)]


def test_two_detectors_give_two_entries_with_their_box_counts() -> None:
    got = _detectors(_box('a', 'yolo11', '1'), _box('b', 'yolo11', '1'), _box('c', 'plates', '3'))
    assert [(d['id'], d['name'], d['version'], d['label'], d['n_boxes']) for d in got] == [
        ('yolo11@1', 'yolo11', '1', 'yolo11', 2),
        ('plates@3', 'plates', '3', 'plates', 1),
    ]


def test_a_box_without_a_stored_origin_adds_no_detector() -> None:
    assert detectors_of([_box('a'), _box('b', None, None)]) == []


def test_one_detector_gives_one_entry() -> None:
    got = _detectors(_box('a', 'yolo11', '1'), _box('b', 'yolo11', '1'))
    assert [d['id'] for d in got] == ['yolo11@1']


def test_a_detector_without_a_version_is_served_by_its_bare_name() -> None:
    got = _detectors(_box('a', 'yolo11'))
    assert [(d['id'], d['version'], d['label']) for d in got] == [('yolo11', None, 'yolo11')]


def test_two_versions_of_one_model_are_two_detectors_and_the_labels_say_which() -> None:
    got = _detectors(
        _box('a', 'yolo11', '1'),
        _box('b', 'yolo11', '2'),
        _box('c', 'yolo11', '2'),
        _box('d', 'plates', '1'),
    )
    assert [(d['id'], d['label'], d['n_boxes']) for d in got] == [
        ('yolo11@1', 'yolo11 (1)', 1),
        ('yolo11@2', 'yolo11 (2)', 2),
        ('plates@1', 'plates', 1),
    ]
