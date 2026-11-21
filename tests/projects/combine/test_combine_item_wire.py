"""A combined item's provenance reaches the wire: ``origin_*`` says where the copy came from and
``combine_*`` carries the conflict a human must decide."""

from __future__ import annotations

from _embedding_registry_fake import DEFAULT_STATE_FIELDS

from src.routers.curation._item_models import ItemDoc
from src.services.curation.wire import ITEM_WIRE_KEYS, serialize_item


COMBINE_KEYS = {
    'origin_project',
    'origin_item_id',
    'origin_image_id',
    'origin_split',
    'combine_conflict',
    'combine_conflict_origins',
    'combine_merged_origins',
}


def test_the_keys_are_on_the_wire_contract_and_the_model() -> None:
    assert COMBINE_KEYS <= ITEM_WIRE_KEYS
    assert set(ItemDoc.model_fields) >= COMBINE_KEYS


def test_an_item_that_never_went_through_a_combine_serves_neutral_values() -> None:
    wire = serialize_item({'crop_id': 'c1'}, state_fields=DEFAULT_STATE_FIELDS)
    assert {k: wire[k] for k in COMBINE_KEYS} == {
        'origin_project': None,
        'origin_item_id': None,
        'origin_image_id': None,
        'origin_split': None,
        'combine_conflict': False,
        'combine_conflict_origins': [],
        'combine_merged_origins': [],
    }
