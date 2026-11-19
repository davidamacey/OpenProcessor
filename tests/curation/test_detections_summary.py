"""``GET /detections/summary``: labels x embedding state, scoped by the shared filter."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.query_fakes import QueryFakeOpenSearch
from src.config import get_curation_config
from src.domain.item_filter import ItemFilter
from src.routers.curation import _common
from src.services.curation import index_bootstrap
from src.services.curation.detections_summary import suggested_embed_request


P = f'{_common.config.api_prefix}/projects/default'


def _doc(
    crop_id: str, name: str | None, state: str | None, *, vector: bool = False
) -> dict[str, Any]:
    doc: dict[str, Any] = {'crop_id': crop_id, 'confidence': 0.6}
    if name:
        doc['proposal_name'] = name
    if state:
        doc['embedding_state'] = state
    if vector:
        doc['pe_embedding'] = [1.0]
    return doc


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Any:
    docs = [
        _doc('a', 'person', 'embedded', vector=True),
        _doc('b', 'person', 'not_selected'),
        _doc('c', 'person', 'not_selected'),
        _doc('d', 'car', 'embedded', vector=True),
        _doc('e', 'car', 'failed'),
        _doc('f', 'dog', None),
        _doc('g', None, 'deferred'),
    ]
    fake = QueryFakeOpenSearch({get_curation_config().items_index: {d['crop_id']: d for d in docs}})
    monkeypatch.setattr(index_bootstrap, '_INDEXES_BOOTSTRAPPED', {'default'})
    from _curation_app import mount_curation_routers

    from src.core.db_session import get_db
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake

    async def no_database() -> Any:  # a dry run enqueues no job, so it opens no session
        yield None

    app.dependency_overrides[get_db] = no_database
    with TestClient(app) as c:
        yield c


def test_the_summary_waits_for_the_vectors(client: TestClient) -> None:
    """Every label count carries an embedding breakdown, which reads the vector tables (lane S3)."""
    r = client.get(f'{P}/detections/summary', params={'class_name': 'person'})
    assert r.status_code == 400
    assert 'vectors filter has not moved' in r.json()['detail']


def test_the_suggested_reprocess_is_postable_and_selects_the_missing(client: TestClient) -> None:
    suggestion = suggested_embed_request(ItemFilter(class_names=['person']))
    assert suggestion is not None
    wire = suggestion.model_dump(mode='json')
    assert wire['scopes'] == ['embed']
    assert wire['embed']['only_missing'] is True
    assert wire['dry_run'] is True
    flt = wire['targets']['filter']
    assert flt['class_names'] == ['person']
    assert flt['embedding_state'] == ['not_selected', 'deferred', 'failed']
    posted = client.post(f'{P}/reprocess', json=wire)
    assert posted.status_code == 200, posted.text
    assert posted.json()['dry_run'] is True
