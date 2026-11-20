"""List endpoints stop shipping ``class_id_history`` and the vector fields. The record's lists build an
item from its own tables, so the check is on the served page: the review queue here, ``GET /regions``
in ``test_regions_route.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.routers.curation import _common


if TYPE_CHECKING:
    import pytest


P = f'{_common.config.api_prefix}/projects/default'


def test_a_served_review_page_carries_no_history_or_vector_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from curation.crops_route_fakes import record
    from curation.review_rail_fakes import review_client, serve_review_queue

    client = review_client(monkeypatch)
    serve_review_queue(client.app, monkeypatch, records=[record(1), record(2)])
    r = client.get(f'{P}/review/to_label')
    assert r.status_code == 200, r.text
    items = r.json()['items']
    assert len(items) == 2
    for item in items:
        assert 'class_id_history' not in item
        assert not [k for k in item if k.startswith(('vec_', 'boxvec_')) or k == 'pe_embedding']
