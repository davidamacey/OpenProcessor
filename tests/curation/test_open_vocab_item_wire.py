"""Open-vocabulary provenance on the item wire and the ``GET /crops`` filters."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from _embedding_registry_fake import DEFAULT_STATE_FIELDS

from curation.crops_route_fakes import Scripted, assert_not_moved, refusing_client, scripted_client
from src.services.curation.wire import item_list_source_excludes, serialize_item


if TYPE_CHECKING:
    import pytest

URL = '/curation/projects/default/crops'
POLY = [[0.1, 0.2], [0.3, 0.2], [0.3, 0.5]]


def _doc(crop_id: str, **over: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        'crop_id': crop_id,
        'image_id': f'img-{crop_id}',
        'bbox_norm': [0.1, 0.2, 0.3, 0.5],
        'class_source': 'open_vocab_proposal',
        'class_name': 'cone',
        'class_detector': 'sam3',
        'source_prompt': 'traffic cone',
        'open_vocab_set': 'street',
        'open_vocab_revision': 3,
        'mask_polygon': POLY,
        'updated_at': '2026-10-01T00:00:00+00:00',
    }
    doc.update(over)
    return doc


def test_the_item_wire_carries_the_provenance_and_the_outline() -> None:
    wire = serialize_item(_doc('a'), state_fields=DEFAULT_STATE_FIELDS)
    assert wire['source_prompt'] == 'traffic cone'
    assert wire['open_vocab_set'] == 'street'
    assert wire['open_vocab_revision'] == 3
    assert wire['mask_polygon'] == POLY
    assert wire['class_detector'] == 'sam3'


def test_an_ordinary_item_has_the_keys_with_null_values() -> None:
    wire = serialize_item({'crop_id': 'plain', 'image_id': 'i'}, state_fields=DEFAULT_STATE_FIELDS)
    assert [wire[k] for k in ('source_prompt', 'open_vocab_set', 'open_vocab_revision')] == [
        None,
        None,
        None,
    ]
    assert wire['mask_polygon'] is None


def test_list_endpoints_do_not_fetch_the_outline() -> None:
    assert 'mask_polygon' in item_list_source_excludes(['pe_embedding'])


def test_the_open_vocab_filters_wait_for_their_family(monkeypatch: pytest.MonkeyPatch) -> None:
    # lane S8d moves them and restores the rule of the old cases: a set and a prompt narrow the list
    refusing = refusing_client(monkeypatch)
    assert_not_moved(refusing, 'open_vocab', 'open_vocab_set', open_vocab_set='street')
    assert_not_moved(refusing, 'open_vocab', 'source_prompt', source_prompt='traffic cone')


def test_the_class_source_of_a_proposal_reaches_the_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = Scripted()
    client = scripted_client(monkeypatch, script)
    r = client.get(URL, params={'class_source': 'open_vocab_proposal'})
    assert r.status_code == 200, r.text
    assert script.page_calls[-1]['filter'].class_source == 'open_vocab_proposal'
