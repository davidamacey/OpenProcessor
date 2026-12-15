"""The object id of a box of a later detector holds that detector's id text; the main detector's
boxes keep today's id, and every place that builds an id from a box of a known detector says so."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.domain.detector_ids import detector_id
from src.services.curation.dataset_import.image_plan import SplitBoxes, _parent_candidates
from src.services.curation.ingest_index import ImageContext
from src.services.curation.item_doc import DetectedItem, detector_crop_id
from src.services.detection.geometry import crop_id
from tests._fake_args import fake_as


BOX = [0.1, 0.2, 0.5, 0.6]


def test_the_main_detectors_id_is_todays_id() -> None:
    assert crop_id('img', BOX) == crop_id('img', BOX, detector=None)
    assert crop_id('img', BOX) == '6085deac14ea0fb925dcdb19f77eadbc'


def test_a_later_detectors_id_differs_is_stable_and_per_detector() -> None:
    a = crop_id('img', BOX, detector=detector_id('car-det', '2'))
    b = crop_id('img', BOX, detector=detector_id('type-det', '1'))
    assert a == crop_id('img', BOX, detector=detector_id('car-det', '2'))
    assert len({a, b, crop_id('img', BOX)}) == 3
    assert crop_id('img', BOX, detector=detector_id('car-det', '3')) != a


def _item(det_source: int, name: str | None = 'car-det', version: str | None = '2') -> DetectedItem:
    return DetectedItem(
        (0, 0, 1, 1), 0.9, box_detector=name, box_detector_version=version, det_source=det_source
    )


def test_the_main_detectors_item_keeps_the_plain_id_even_with_its_origin_stored() -> None:
    assert detector_crop_id('img', BOX, _item(0)) == crop_id('img', BOX)


def test_a_later_detectors_item_gets_the_id_of_its_detector() -> None:
    assert detector_crop_id('img', BOX, _item(1)) == crop_id(
        'img', BOX, detector=detector_id('car-det', '2')
    )
    assert detector_crop_id('img', BOX, _item(1)) != detector_crop_id('img', BOX, _item(0))


def test_a_later_detectors_item_without_its_origin_is_refused() -> None:
    with pytest.raises(ValueError, match='box_detector'):
        detector_crop_id('img', BOX, _item(1, name=None, version=None))


def _import_ctx() -> Any:
    return SimpleNamespace(
        parents='detect',
        profile=None,
        resolved=SimpleNamespace(targets={}),
    )


def test_the_import_parent_candidate_has_the_id_the_ingest_writes_for_the_detection() -> None:
    img = SimpleNamespace(image_id='img', width=100, height=100)
    main = DetectedItem((10, 20, 50, 60), 0.9, class_name='car')
    later = DetectedItem(
        (10, 20, 50, 60), 0.9, class_name='car',
        box_detector='car-det', box_detector_version='2', det_source=1,
    )  # fmt: skip
    boxes = SimpleNamespace(regions=[True])
    cands, _ = _parent_candidates(
        _import_ctx(),
        [],
        fake_as(SplitBoxes, boxes),
        [main, later],
        fake_as(ImageContext, img),
        frozenset(),
    )
    assert [c.key for c in cands] == [
        crop_id('img', BOX),
        crop_id('img', BOX, detector=detector_id('car-det', '2')),
    ]
