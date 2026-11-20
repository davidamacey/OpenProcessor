"""The embedding filters and the review ``all`` tab read the primary space, not the 0.6.0 names.

After a flip the vector is ``vec_<key>`` and its state ``vec_<key>_state``; a filter that still
asked for ``pe_embedding`` / ``embedding_state`` would count the retired space (embeddings plan
5.4).
"""

from __future__ import annotations

from typing import Any

import pytest
from _embedding_registry_fake import new_space
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.crops_route_fakes import assert_not_moved, refusing_client
from src.domain.embedding_spaces import Target
from src.routers.curation import _common
from src.services.curation import index_bootstrap


VECTOR = 'vec_mobileclip2_s2_v1'
STATE = 'vec_mobileclip2_s2_v1_state'


class _RecordingOS:
    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []

    async def search(self, *, index: str, body: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.bodies.append(body)
        return {'hits': {'total': {'value': 0}, 'hits': []}, 'aggregations': {}}

    async def count(self, *, index: str, body: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.bodies.append(body)
        return {'count': 0}


@pytest.fixture
def fake_os() -> _RecordingOS:
    return _RecordingOS()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, fake_os: _RecordingOS, embedding_registry: Any) -> Any:
    monkeypatch.setattr(index_bootstrap, '_INDEXES_BOOTSTRAPPED', {'default'})
    from _curation_app import mount_curation_routers

    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    embedding_registry.add(new_space(Target.ITEM, 'mobileclip2_s2'), primary=True)
    app = mount_curation_routers(FastAPI(), curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake_os
    with TestClient(app) as c:
        yield c


P = f'{_common.config.api_prefix}/projects/default'


def test_the_embedding_filters_wait_for_the_vectors_family(monkeypatch: pytest.MonkeyPatch) -> None:
    # lane S3 moves them and restores the rule of the old cases: after a flip the filter asks for the
    # primary space's vector and state, never the retired names
    refusing = refusing_client(monkeypatch)
    assert_not_moved(refusing, 'vectors', 'embedding_state', embedding_state='embedded')
    assert_not_moved(refusing, 'vectors', 'embedding_state', embedding_state='failed')


def test_the_all_review_tab_waits_for_the_cluster_fit_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the tab reads the cluster membership, which lane S6a moves
    assert_not_moved(refusing_client(monkeypatch), 'cluster fit', 'review_tab', review_tab='all')


def test_semantic_search_requires_the_primary_vector(client: TestClient) -> None:
    r = client.get(f'{P}/methods')
    assert r.status_code == 200, r.text
    (entry,) = [s for s in r.json()['strategies'] if s['id'] == 'semantic_search']
    assert entry['requires_field'] == VECTOR
