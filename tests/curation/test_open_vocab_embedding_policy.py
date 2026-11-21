"""Items the full-image SAM 3 pass writes follow the project's embedding policy,
can be selected by origin, and are embedded later like any other detection."""

from __future__ import annotations

import pytest
from _embedding_registry_fake import DEFAULT_WRITE_FIELDS

from curation.open_vocab_fixtures import StatefulRegistry
from src.domain.item_filter import ItemFilter


pytestmark = pytest.mark.usefixtures('offline_photos')


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> StatefulRegistry:
    reg = StatefulRegistry()
    monkeypatch.setattr('src.services.curation.open_vocab_run.get_class_registry', lambda: reg)
    return reg


def test_origin_sam3_means_the_item_carries_a_prompt_set() -> None:
    from curation.query_fakes import matches
    from src.services.curation.item_filter import item_filter_clauses

    query = {
        'bool': {
            'filter': item_filter_clauses(
                ItemFilter(origin=['sam3']), embedding=DEFAULT_WRITE_FIELDS
            )
        }
    }
    assert matches({'open_vocab_set': 'street'}, query)
    assert not matches({'proposal_name': 'car'}, query)
