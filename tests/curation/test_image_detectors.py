"""A photo's boxes say which detector found them, and the photo lists its detectors.

The detector of an object is its box-origin pair (`box_detector`, `box_detector_version`), never
`class_detector`: a person or the VLM relabelling an object does not move it to another detector.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.query_fakes import QueryFakeOpenSearch
from src.config import IndexRole, index_name
from src.config.curation_accessors import base_curation_config
from src.routers.curation import images_view as route
from src.services.curation.image_boxes import boxes_of, detectors_of


if TYPE_CHECKING:
    import pytest

CFG = base_curation_config()
BASE = '/curation/projects/default'


def _item(crop_id: str, **extra: Any) -> tuple[str, dict[str, Any]]:
    return crop_id, {'crop_id': crop_id, 'bbox_norm': [0.1, 0.1, 0.5, 0.5], **extra}


def _detectors(*docs: tuple[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [d.model_dump() for d in detectors_of(boxes_of(docs))]


def test_two_detectors_give_two_entries_with_their_box_counts() -> None:
    got = _detectors(
        _item('a', box_detector='yolo11', box_detector_version='1'),
        _item('b', box_detector='yolo11', box_detector_version='1'),
        _item('c', box_detector='plates', box_detector_version='3'),
    )
    assert [(d['id'], d['name'], d['version'], d['label'], d['n_boxes']) for d in got] == [
        ('yolo11@1', 'yolo11', '1', 'yolo11', 2),
        ('plates@3', 'plates', '3', 'plates', 1),
    ]


def test_the_boxes_carry_their_detector_name_and_version() -> None:
    (box,) = boxes_of([_item('a', box_detector='yolo11', box_detector_version='1')])
    assert (box.detector, box.detector_version) == ('yolo11', '1')


def test_a_class_decision_does_not_move_a_box_to_another_detector() -> None:
    got = _detectors(
        _item(
            'a',
            box_detector='yolo11',
            box_detector_version='1',
            class_detector='human',
            class_detector_version='1',
        ),
    )
    assert [(d['id'], d['n_boxes']) for d in got] == [('yolo11@1', 1)]


def test_a_region_box_and_an_object_without_a_stored_origin_add_no_detector() -> None:
    docs = (
        _item(
            'a',
            region_boxes=[{'box_id': 'r1', 'bbox_norm': [0.2, 0.2, 0.3, 0.3], 'state': 'accepted'}],
        ),
        _item('b', box_detector=None, box_detector_version=None),
    )
    boxes = boxes_of(docs)
    assert all(b.detector is None and b.detector_version is None for b in boxes)
    assert detectors_of(boxes) == []


def test_one_detector_gives_one_entry() -> None:
    got = _detectors(
        _item('a', box_detector='yolo11', box_detector_version='1'),
        _item('b', box_detector='yolo11', box_detector_version='1'),
    )
    assert [d['id'] for d in got] == ['yolo11@1']


def test_a_detector_without_a_version_is_served_by_its_bare_name() -> None:
    got = _detectors(_item('a', box_detector='yolo11'))
    assert [(d['id'], d['version'], d['label']) for d in got] == [('yolo11', None, 'yolo11')]


def test_two_versions_of_one_model_are_two_detectors_and_the_labels_say_which() -> None:
    got = _detectors(
        _item('a', box_detector='yolo11', box_detector_version='1'),
        _item('b', box_detector='yolo11', box_detector_version='2'),
        _item('c', box_detector='yolo11', box_detector_version='2'),
        _item('d', box_detector='plates', box_detector_version='1'),
    )
    assert [(d['id'], d['label'], d['n_boxes']) for d in got] == [
        ('yolo11@1', 'yolo11 (1)', 1),
        ('yolo11@2', 'yolo11 (2)', 2),
        ('plates@1', 'plates', 1),
    ]


def test_the_image_detail_serves_the_detectors_and_each_box_names_its_detector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from _curation_app import mount_curation_routers

    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    def _doc(crop_id: str, rank: int, **extra: Any) -> dict[str, Any]:
        return {
            'crop_id': crop_id,
            'image_id': 'img-a',
            'crop_rank_in_image': rank,
            'bbox_norm': [0.1, 0.1, 0.5, 0.5],
            **extra,
        }

    fake = QueryFakeOpenSearch(
        {
            CFG.items_index: {
                'a': _doc('a', 1, box_detector='yolo11', box_detector_version='1'),
                'b': _doc('b', 2, box_detector='plates', box_detector_version='3'),
                'c': _doc('c', 3),
            },
            index_name(CFG, IndexRole.IMAGES): {
                'img-a': {'image_id': 'img-a', 'width': 640, 'height': 480, 'source': 'disk'}
            },
        }
    )

    async def _policy() -> str:
        return 'store'

    monkeypatch.setattr(route, 'get_location_policy', _policy)
    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    body = TestClient(app).get(f'{BASE}/images/img-a').json()
    assert [(d['id'], d['n_boxes']) for d in body['detectors']] == [
        ('yolo11@1', 1),
        ('plates@3', 1),
    ]
    by_item = {b['crop_id']: (b['detector'], b['detector_version']) for b in body['boxes']}
    assert by_item == {'a': ('yolo11', '1'), 'b': ('plates', '3'), 'c': (None, None)}
