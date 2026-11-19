"""``audit_outcome``: the audited crops whose human verdict was agree, detector_wrong, vlm_wrong
or both_wrong, on the shared item filter and as a query parameter of ``GET /crops``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from _embedding_registry_fake import DEFAULT_WRITE_FIELDS
from pydantic import ValidationError

from curation._cluster_cards_helpers import curation_client
from curation.crops_route_fakes import Scripted, scripted_client
from curation.query_fakes import QueryFakeOpenSearch
from src.config.curation_accessors import base_curation_config
from src.domain.item_filter import ItemFilter
from src.services.curation.item_filter import item_filter_clauses


if TYPE_CHECKING:
    from fastapi.testclient import TestClient

ITEMS = base_curation_config().items_index
URL = '/curation/projects/default'


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    return curation_client(QueryFakeOpenSearch({ITEMS: {}}), monkeypatch)


def test_the_clause_is_the_reports_own_verdict_set_narrowed_to_the_outcomes() -> None:
    (clause,) = item_filter_clauses(
        ItemFilter(audit_outcome=['agree', 'vlm_wrong']), embedding=DEFAULT_WRITE_FIELDS
    )
    filters = clause['bool']['filter']
    assert {'term': {'audit_sample': True}} in filters
    assert {'term': {'class_validated': True}} in filters
    assert {'terms': {'audit_outcome': ['agree', 'vlm_wrong']}} in filters


def test_an_unknown_outcome_is_refused() -> None:
    with pytest.raises(ValidationError):
        ItemFilter(audit_outcome=['sort_of_right'])


def test_the_outcomes_reach_the_list_service_as_one_filter_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # What the field matches (a validated sample with that verdict, an or across outcomes, an
    # undone verdict never listed) is tests/storage/test_item_filter_rules.py.
    script = Scripted()
    listed = scripted_client(monkeypatch, script)
    for outcomes in (['detector_wrong'], ['agree', 'both_wrong']):
        resp = listed.get(f'{URL}/crops', params={'audit_outcome': outcomes})
        assert resp.status_code == 200, resp.text
        assert script.page_calls[-1]['filter'].audit_outcome == outcomes


def test_the_query_parameter_rejects_an_unknown_outcome(client: TestClient) -> None:
    resp = client.get(f'{URL}/crops', params={'audit_outcome': 'sort_of_right'})
    assert resp.status_code == 422
