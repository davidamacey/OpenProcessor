"""``audit_outcome``: the audited crops whose human verdict was agree, detector_wrong, vlm_wrong
or both_wrong, on the shared item filter and as a query parameter of ``GET /crops``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from curation.crops_route_fakes import Scripted, scripted_client


if TYPE_CHECKING:
    import pytest


URL = '/curation/projects/default'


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
