"""The box origin: ``box_detector`` and ``box_detector_version`` say which detector found an object's
box. Written once at ingest, never changed by a class decision, cleared by a person's move of the
box and restored by its undo; a drawn object never has it (``INTERFACE.md`` section 8)."""

from __future__ import annotations

from typing import Any

from src.clients.curation_opensearch.bodies_core import _items_body
from src.clients.curation_opensearch.items_extra import DETECTOR_MAPPING
from src.services.curation.class_label import ItemLabel, class_label_update
from src.services.curation.edit_history import (
    GEOMETRY_FIELDS,
    EditKind,
    find_edit_undo,
    restore_edit_state,
)
from src.services.curation.item_doc import DETECTOR_FIELDS, DetectedItem, build_item_doc
from src.services.curation.item_geometry import geometry_edit_merger
from src.services.curation.wire import serialize_item


PAIR = ('box_detector', 'box_detector_version')


def _doc(item: DetectedItem) -> dict[str, Any]:
    return build_item_doc(
        vector_field='pe_embedding',
        state_field='embedding_state',
        crop_id='c1',
        image_id='i1',
        image_path='/data/a.jpg',
        source='t',
        request_id='r',
        bbox_norm=[0.1, 0.1, 0.5, 0.5],
        item=item,
        now='2026-01-01T00:00:00Z',
        crop_area_norm=0.16,
        crop_rank_in_image=1,
        blur_full_var=None,
        blur_lap_var=None,
        blur_lap_ratio=None,
    )


def test_the_pair_is_written_once_with_the_other_detector_fields() -> None:
    doc = _doc(DetectedItem((0, 0, 1, 1), 0.9, box_detector='car-det', box_detector_version='2'))
    assert (doc['box_detector'], doc['box_detector_version']) == ('car-det', '2')
    assert set(PAIR) <= set(DETECTOR_FIELDS)


def test_an_item_without_an_origin_writes_no_pair_and_det_source_is_not_stored() -> None:
    doc = _doc(DetectedItem((0, 0, 1, 1), 0.9))
    assert not set(PAIR) & set(doc)
    assert 'det_source' not in _doc(
        DetectedItem((0, 0, 1, 1), 0.9, box_detector='a', box_detector_version='1', det_source=2)
    )


def test_the_mapping_holds_both_keywords_and_the_index_body_carries_them() -> None:
    for name in PAIR:
        assert DETECTOR_MAPPING[name] == {'type': 'keyword'}
    props = _items_body()['mappings']['properties']
    assert all(props[name] == {'type': 'keyword'} for name in PAIR)


def test_a_class_decision_leaves_the_pair() -> None:
    stored = _doc(DetectedItem((0, 0, 1, 1), 0.9, box_detector='car-det', box_detector_version='2'))
    label = ItemLabel.human(class_id=3, class_name='car', label_source='human', writer='human:test')
    update = class_label_update(stored, label)
    assert not set(PAIR) & set(update)


def _moved(stored: dict[str, Any]) -> dict[str, Any]:
    stored = {**stored, 'geometry_revision': 0}
    merger = geometry_edit_merger(
        (0.2, 0.2, 0.6, 0.6), expected_revision=0, drop_region_box_ids=[], resets={}
    )
    return {**stored, **merger(stored)}


def test_a_move_clears_the_pair_and_the_undo_restores_it() -> None:
    stored = _doc(DetectedItem((0, 0, 1, 1), 0.9, box_detector='car-det', box_detector_version='2'))
    moved = _moved(stored)
    assert moved['box_detector'] is None
    assert moved['box_detector_version'] is None
    entry = find_edit_undo(moved['edit_history'], EditKind.GEOMETRY)
    assert entry is not None
    restored = restore_edit_state(entry, EditKind.GEOMETRY, current=moved)
    assert (restored['box_detector'], restored['box_detector_version']) == ('car-det', '2')


def test_the_undo_state_of_a_move_names_the_pair() -> None:
    assert set(PAIR) <= set(GEOMETRY_FIELDS)


def test_a_move_of_an_item_without_an_origin_stays_without() -> None:
    moved = _moved(_doc(DetectedItem((0, 0, 1, 1), 0.9)))
    assert moved['box_detector'] is None


def test_the_wire_item_is_not_changed_by_the_pair() -> None:
    from _embedding_registry_fake import DEFAULT_STATE_FIELDS

    doc = _doc(DetectedItem((0, 0, 1, 1), 0.9, box_detector='a', box_detector_version='1'))
    serialize_item(doc, state_fields=DEFAULT_STATE_FIELDS)
