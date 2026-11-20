"""The embedding clauses and the wire/doc side of ``embedding_state``."""

from __future__ import annotations

from _embedding_registry_fake import DEFAULT_STATE_FIELDS

from curation.query_fakes import matches
from src.domain.embedding_state import EMBEDDED, FAILED, embedded_clause, not_embedded_clause
from src.routers.curation._item_models import ItemDoc
from src.services.curation.wire import serialize_item


def test_clauses_partition_the_items() -> None:
    with_vec = {'pe_embedding': [0.1]}
    without = {'crop_id': 'x'}
    assert matches(with_vec, embedded_clause('pe_embedding'))
    assert not matches(without, embedded_clause('pe_embedding'))
    assert matches(without, not_embedded_clause('pe_embedding'))
    assert not matches(with_vec, not_embedded_clause('pe_embedding'))


def test_clauses_take_another_field() -> None:
    assert embedded_clause('other') == {'exists': {'field': 'other'}}
    assert not_embedded_clause('other') == {'bool': {'must_not': [{'exists': {'field': 'other'}}]}}


def test_wire_carries_the_state_of_each_space_and_omits_a_missing_one() -> None:
    doc = {'crop_id': 'c', 'embedding_state': FAILED, 'vec_x_state': EMBEDDED}
    both = {'pe_core_l14_336_v1': 'embedding_state', 'x_v1': 'vec_x_state'}
    assert serialize_item(doc, state_fields=both)['embedding_states'] == {
        'pe_core_l14_336_v1': FAILED,
        'x_v1': EMBEDDED,
    }
    legacy = serialize_item({'crop_id': 'c'}, state_fields=DEFAULT_STATE_FIELDS)
    assert legacy['embedding_states'] == {}


def test_item_doc_model_exposes_the_field() -> None:
    assert 'embedding_states' in ItemDoc.model_fields
