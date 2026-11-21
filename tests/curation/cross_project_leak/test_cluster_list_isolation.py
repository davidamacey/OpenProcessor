"""``GET {P}/clusters``: cards, review counts, facets and representatives come from the bound
project's serving partition in the record, and the route reaches no search index (pending the wave
run: needs PostgreSQL 18)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from fastapi.testclient import TestClient

from curation.cross_project_leak._cluster_rows import CLUSTERED_ITEMS, serve_clusters
from curation.cross_project_leak._constants import (
    CLASS_NAMES,
    SCOPED,
    SLUGS,
    cluster_uid,
    crop_wire_id,
)


if TYPE_CHECKING:
    from curation.cross_project_leak._transport import LeakEnv


pytestmark = pytest.mark.db


@pytest.fixture
def served(leak_env: LeakEnv) -> LeakEnv:
    serve_clusters(leak_env.pg_conninfo, leak_env.records)
    return leak_env


def _only_the_bound_project(leak_env: LeakEnv, slug: str, body: dict[str, Any]) -> None:
    """The response names no other project's data, and the route read the record, not a search
    index (the deployment-wide config index is shared by design: the project guard allows it)."""
    text = json.dumps(body)
    for other in (s for s in SLUGS if s != slug):
        assert CLASS_NAMES[other] not in text
        assert cluster_uid(other) not in text
        assert all(crop_wire_id(other, n) not in text for n in CLUSTERED_ITEMS)
    touched = {idx for _b, _m, _u, idx in leak_env.accesses if idx} - {'op_global_configs'}
    assert not touched, f'a cluster screen reached the search service: {touched}'


@pytest.mark.parametrize('slug', SLUGS)
def test_cluster_list_serves_only_the_bound_projects_data(served: LeakEnv, slug: str) -> None:
    client = TestClient(served.app, raise_server_exceptions=False)
    served.accesses.clear()

    resp = client.get(
        f'{SCOPED.format(project=slug)}/clusters',
        params={'per_cluster': 2, 'sort': 'needs_review_desc'},
    )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert [c['cluster_uid'] for c in body['items']] == [cluster_uid(slug)]
    (card,) = body['items']
    assert (card['size'], card['validated_count']) == (len(CLUSTERED_ITEMS), 2)
    assert card['dominant_class_name'] == CLASS_NAMES[slug]
    assert card['review_counts'], 'the counted review tabs are served'
    assert body['truncated'] is False
    assert card['representatives'], 'the card serves representatives'
    assert {r['crop_id'] for r in card['representatives']} <= {
        crop_wire_id(slug, n) for n in CLUSTERED_ITEMS
    }
    _only_the_bound_project(served, slug, body)


@pytest.mark.parametrize('slug', SLUGS)
def test_cluster_facets_serve_only_the_bound_projects_data(served: LeakEnv, slug: str) -> None:
    client = TestClient(served.app, raise_server_exceptions=False)
    served.accesses.clear()

    resp = client.get(f'{SCOPED.format(project=slug)}/clusters/{cluster_uid(slug)}/facets')

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body['total'] == len(CLUSTERED_ITEMS)
    _only_the_bound_project(served, slug, body)


@pytest.mark.parametrize('slug', SLUGS)
def test_cluster_card_serves_only_the_bound_projects_data(served: LeakEnv, slug: str) -> None:
    client = TestClient(served.app, raise_server_exceptions=False)
    served.accesses.clear()

    resp = client.get(f'{SCOPED.format(project=slug)}/clusters/{cluster_uid(slug)}')

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body['cluster_uid'] == cluster_uid(slug)
    assert body['size'] == len(CLUSTERED_ITEMS)
    assert {r['crop_id'] for r in body['representatives']} <= {
        crop_wire_id(slug, n) for n in CLUSTERED_ITEMS
    }
    _only_the_bound_project(served, slug, body)


@pytest.mark.parametrize('slug', SLUGS)
def test_cluster_representatives_serve_only_the_bound_projects_items(
    served: LeakEnv, slug: str
) -> None:
    client = TestClient(served.app, raise_server_exceptions=False)
    served.accesses.clear()

    resp = client.get(f'{SCOPED.format(project=slug)}/clusters/representatives')

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert list(body['clusters']) == [cluster_uid(slug)]
    assert {r['crop_id'] for r in body['clusters'][cluster_uid(slug)]} <= {
        crop_wire_id(slug, n) for n in CLUSTERED_ITEMS
    }
    _only_the_bound_project(served, slug, body)


def test_a_foreign_projects_cluster_is_not_found(served: LeakEnv) -> None:
    client = TestClient(served.app, raise_server_exceptions=False)

    resp = client.get(f'{SCOPED.format(project="alpha")}/clusters/{cluster_uid("beta")}')

    assert resp.status_code == 404
    assert resp.json()['detail']['error'] == 'cluster_not_found'
