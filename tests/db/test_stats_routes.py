"""``GET /stats/dataset`` over the record's summaries (lane S2b), on the items of
``test_review_routes``: 17 items; ``h1`` (human) and ``i1`` (import) validated, ``t1`` held out.
The unfiltered numbers come from the ``_now`` views, the filtered ones from a grouped read of the
filtered items; both must say the same where they overlap. Run by the wave (needs PostgreSQL)."""

from __future__ import annotations

import pytest
from _curation_app import SCOPED
from fastapi.testclient import TestClient


pytest_plugins = ['_records_world', 'test_review_routes']
pytestmark = pytest.mark.db


def _stats(client: TestClient, **params: str) -> dict:
    response = client.get(f'{SCOPED}/stats/dataset', params=params)
    assert response.status_code == 200, response.text
    return response.json()


def test_the_dashboard_counts_are_exact_from_the_summaries(client) -> None:
    body = _stats(client)
    assert body['total_crops'] == 17
    assert body['validated'] == 2
    assert body['validated_by_import'] == 1
    assert body['test_holdout'] == 1
    assert body['labeled']['by_human'] == 1
    assert body['labeled']['by_import'] == 1
    assert body['labeled']['by_vlm'] == 2
    assert body['labeled']['total'] == 7
    assert body['unlabeled']['no_label_source'] == 10
    assert sum(b['doc_count'] for b in body['by_source']) == 17
    assert body['embedding'] is None, 'unknown until the vector tables are on the record'
    assert 'join_truncated' not in body


def test_a_filter_counts_the_items_it_selects_the_same_way(client) -> None:
    body = _stats(client, review_status='validated')
    assert body['total_crops'] == 2
    assert body['validated'] == 2
    assert body['labeled']['by_human'] == 1
    assert body['labeled']['by_import'] == 1


def test_an_unbuildable_filter_is_a_400(client) -> None:
    refused = client.get(f'{SCOPED}/stats/dataset', params={'min_area': 0.9, 'max_area': 0.1})
    assert refused.status_code == 400
