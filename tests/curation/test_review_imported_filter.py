"""The ``imported`` review_tab filter value: validated labels a dataset import wrote.

It is not a review queue (every queue excludes validated items), so it filters ``GET /crops`` as
``review_tab=imported`` for spot checks. The object list answers it from the record once lane S2b
moves the review tabs.
"""

from __future__ import annotations

from typing import Any

import pytest
from _msearch_fake import install_msearch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.crops_route_fakes import BASE, assert_not_moved, refusing_client
from curation.query_fakes import QueryFakeOpenSearch
from src.config.curation_accessors import base_curation_config


ITEMS = base_curation_config().items_index


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Any:
    from _curation_app import mount_curation_routers

    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    async def _noop(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr('src.services.curation.index_bootstrap.ensure_indexes', _noop)
    fake = install_msearch(QueryFakeOpenSearch({ITEMS: {}}))
    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    with TestClient(app) as c:
        yield c


def test_the_filter_value_waits_for_the_review_family(monkeypatch: pytest.MonkeyPatch) -> None:
    # Lane S2b moves the review tabs onto the record and proves the old rules there: validated
    # imported labels only, the frozen split out, narrowed by import, split and class.
    assert_not_moved(refusing_client(monkeypatch), 'review', 'review_tab', review_tab='imported')


def test_it_is_not_served_as_a_queue(client: TestClient) -> None:
    ids = {t['id'] for t in client.get(f'{BASE}/review/tabs').json()['tabs']}
    assert 'imported' not in ids
    assert client.get(f'{BASE}/review/imported').status_code == 404
