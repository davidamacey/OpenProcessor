"""The box origin of a dataset import's objects at the ingest commit (S7a, ruling 5).

An object that names ``(dataset_import, <import id>)`` as its box origin belongs to the photo's
``import`` analyser and its detection row carries ``import_id``; any other unknown origin is still
refused, and a detector object of the same photo keeps its detector analyser and no ``import_id``.
"""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock

from src.services.curation.ingest_index import PreparedImage
from src.services.curation.ingest_objects import (
    IMPORT_ANALYSER_NAME,
    ImportOrigin,
    detection_row,
    origin_analyser,
)
from src.services.curation.item_doc import DetectedItem


IMPORT_ID = str(uuid.uuid4())


def _prepared(items: list[DetectedItem], origin: ImportOrigin | None) -> PreparedImage:
    return PreparedImage(
        MagicMock(),
        items,
        [f'c{i}' for i in range(len(items))],
        [[0.1, 0.1, 0.5, 0.5]] * len(items),
        10.0,
        [5.0] * len(items),
        None,
        [],
        import_origin=origin,
    )


def _item(detector: str | None, version: str | None) -> DetectedItem:
    return DetectedItem(
        bbox_pixel=(1.0, 1.0, 5.0, 5.0),
        score=1.0,
        class_name='car',
        box_detector=detector,
        box_detector_version=version,
    )


def test_an_object_naming_the_import_belongs_to_the_import_analyser() -> None:
    origin = ImportOrigin(IMPORT_ID)
    imported = _item(IMPORT_ANALYSER_NAME, IMPORT_ID)
    p = _prepared([imported], origin)
    assert origin_analyser(p, imported, {}, None, 77) == 77


def test_an_object_of_another_import_or_no_import_is_an_unknown_origin() -> None:
    other = _item(IMPORT_ANALYSER_NAME, str(uuid.uuid4()))
    assert origin_analyser(_prepared([other], ImportOrigin(IMPORT_ID)), other, {}, None, 77) is None
    assert origin_analyser(_prepared([other], None), other, {}, None, None) is None


def test_a_detector_object_of_the_same_photo_keeps_its_detector_analyser() -> None:
    detected = _item('yolo', 'v1')
    p = _prepared([detected], ImportOrigin(IMPORT_ID))
    assert origin_analyser(p, detected, {('yolo', 'v1'): 5}, None, 77) == 5


def test_the_detection_row_of_an_imported_object_carries_the_import_id() -> None:
    p = _prepared([_item(IMPORT_ANALYSER_NAME, IMPORT_ID)], ImportOrigin(IMPORT_ID))
    row = detection_row(p, 0, 77, open_vocab=False, imported=True)
    assert row['import_id'] == uuid.UUID(IMPORT_ID)
    assert detection_row(p, 0, 5, open_vocab=False)['import_id'] is None


def test_a_detector_object_an_import_proposed_carries_the_import_id_on_its_detector_row() -> None:
    proposed = _item('yolo', 'v1')
    proposed.extra_fields = {'proposed_by_import': IMPORT_ID}
    p = _prepared([proposed], ImportOrigin(IMPORT_ID))
    assert origin_analyser(p, proposed, {('yolo', 'v1'): 5}, None, 77) == 5
    assert detection_row(p, 0, 5, open_vocab=False)['import_id'] == uuid.UUID(IMPORT_ID)
