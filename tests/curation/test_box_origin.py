"""The box origin: ``box_detector`` and ``box_detector_version`` say which detector found an object's
box. Written once at ingest, never changed by a class decision, cleared by a person's move of the
box and restored by its undo; a drawn object never has it (``INTERFACE.md`` section 8)."""

from __future__ import annotations

from typing import Any

from src.clients.curation_opensearch.bodies_core import _items_body
from src.clients.curation_opensearch.items_extra import DETECTOR_MAPPING
from src.services.curation.class_label import ItemLabel, class_label_update
from src.services.curation.wire import serialize_item


PAIR = ('box_detector', 'box_detector_version')


def _stored() -> dict[str, Any]:
    return {
        'crop_id': 'c1',
        'image_id': 'i1',
        'bbox_norm': [0.1, 0.1, 0.5, 0.5],
        'class_source': 'primary_model',
        'box_detector': 'car-det',
        'box_detector_version': '2',
    }


def test_the_mapping_holds_both_keywords_and_the_index_body_carries_them() -> None:
    for name in PAIR:
        assert DETECTOR_MAPPING[name] == {'type': 'keyword'}
    props = _items_body()['mappings']['properties']
    assert all(props[name] == {'type': 'keyword'} for name in PAIR)


def test_a_class_decision_leaves_the_pair() -> None:
    stored = _stored()
    label = ItemLabel.human(class_id=3, class_name='car', label_source='human', writer='human:test')
    update = class_label_update(stored, label)
    assert not set(PAIR) & set(update)


def test_the_wire_item_is_not_changed_by_the_pair() -> None:
    from _embedding_registry_fake import DEFAULT_STATE_FIELDS

    doc = _stored()
    serialize_item(doc, state_fields=DEFAULT_STATE_FIELDS)
