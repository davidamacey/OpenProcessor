"""``audit_outcome``: the audited crops whose human verdict was agree, detector_wrong, vlm_wrong
or both_wrong, on the shared item filter and as a query parameter of ``GET /crops``."""

from __future__ import annotations

import pytest
from _embedding_registry_fake import DEFAULT_WRITE_FIELDS
from pydantic import ValidationError

from curation.crops_route_fakes import Scripted, scripted_client
from src.domain.item_filter import ItemFilter
from src.services.curation.item_filter import item_filter_clauses


URL = '/curation/projects/default'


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


def test_the_query_parameter_rejects_an_unknown_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    client = scripted_client(monkeypatch, Scripted())
    resp = client.get(f'{URL}/crops', params={'audit_outcome': 'sort_of_right'})
    assert resp.status_code == 422
