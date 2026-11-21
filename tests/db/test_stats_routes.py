"""``GET /stats/dataset`` over the record's summaries (lane S2b), on the items of
``test_review_routes``: 17 items; ``h1`` (human) and ``i1`` (import) validated, ``t1`` held out.
The unfiltered numbers come from the ``_now`` views, the filtered ones from a grouped read of the
filtered items; both must say the same where they overlap. Run by the wave (needs PostgreSQL)."""

from __future__ import annotations

import asyncio

import pytest
import test_review_routes
from _curation_app import SCOPED
from fastapi.testclient import TestClient

from src.db.session import async_session_factory
from src.services.curation.class_counts import read_class_counts


pytest_plugins = ['_records_world']
# Not a plugin: a plugin module's fixtures reach every test of the session, and its ``client`` would
# replace the one the offline route tests use.
client = test_review_routes.client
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
    # no item of this project has a vector yet: every one is awaiting its embedding (the counts per
    # state against real vectors and gaps are held by tests/db/test_vector_state_counts.py)
    assert body['embedding'] == {
        'embedded': 0,
        'not_embedded': 17,
        'by_state': {'embedded': 0, 'not_selected': 0, 'deferred': 17, 'failed': 0},
    }
    assert 'join_truncated' not in body


def test_a_filter_counts_the_items_it_selects_the_same_way(client) -> None:
    body = _stats(client, review_status='validated')
    assert body['total_crops'] == 2
    assert body['validated'] == 2
    assert body['labeled']['by_human'] == 1
    assert body['labeled']['by_import'] == 1
    assert body['embedding']['by_state']['deferred'] == 2, 'the embedding block follows the filter'


def test_an_unbuildable_filter_is_a_400(client) -> None:
    refused = client.get(f'{SCOPED}/stats/dataset', params={'min_area': 0.9, 'max_area': 0.1})
    assert refused.status_code == 400


def test_class_counts_come_from_the_summaries(client, world) -> None:
    async def read():
        async with async_session_factory()() as session:
            return await read_class_counts(session, world)

    counts = asyncio.run(read())
    assert counts.count == {1: 5, 2: 2}  # c1 c2 c3 h1 i1 | m1 m2
    assert counts.validated.get(1) == 2  # h1 and i1
    assert counts.validated.get(2, 0) == 0
