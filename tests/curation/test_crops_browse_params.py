"""``GET /crops`` honors ``limit``, ``sort``, ``conf_min``/``conf_max`` and,
for ``order=diverse``, ``k``."""

from __future__ import annotations

import json
import uuid
from typing import Any
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.crops_route_fakes import Scripted, counts, record, scripted_client
from src.db.queries.item_filter import FilterScope, item_filter_sql
from src.db.repos.item_reads import object_sort
from src.domain.item_filter import ItemFilter
from src.domain.list_totals import Total
from src.routers.curation import _common
from src.services.curation import diverse_order, index_bootstrap
from src.services.curation.crop_listing import CropPage


class _RecordingOS:
    def __init__(self, n_docs: int = 3) -> None:
        self.docs = {f'c{i}': {'crop_id': f'c{i}', 'confidence': 0.5} for i in range(n_docs)}
        self.bodies: list[dict[str, Any]] = []

    async def search(self, *, index: str, body: dict[str, Any]) -> dict[str, Any]:
        json.dumps(body)  # a FieldInfo leaking into the query would blow up here
        self.bodies.append(body)
        hits = [{'_id': k, '_source': v, 'sort': [k]} for k, v in self.docs.items()]
        return {'hits': {'total': {'value': len(hits)}, 'hits': hits[: body.get('size', 10)]}}

    async def mget(self, *, index: str, body: dict[str, Any], **_: Any) -> dict[str, Any]:
        return {
            'docs': [
                {'_id': i, '_source': self.docs[i], 'found': True}
                for i in body['ids']
                if i in self.docs
            ]
        }

    async def count(self, *, index: str, body: dict[str, Any]) -> dict[str, Any]:
        return {'count': len(self.docs)}


@pytest.fixture
def fake_os() -> _RecordingOS:
    return _RecordingOS()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, fake_os: _RecordingOS) -> Any:
    monkeypatch.setattr(index_bootstrap, '_INDEXES_BOOTSTRAPPED', {'default'})
    from src.core.db_session import get_db
    from src.routers.curation import _raw_opensearch_dep, crops_list, router as curation_router

    monkeypatch.setattr(crops_list, 'current_project_id', lambda: uuid.UUID(int=77))

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake_os

    async def no_database() -> Any:
        yield None

    app.dependency_overrides[get_db] = no_database
    with TestClient(app) as c:
        yield c


P = f'{_common.config.api_prefix}/projects/default'


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> Scripted:
    return Scripted()


@pytest.fixture
def listed(monkeypatch: pytest.MonkeyPatch, script: Scripted) -> TestClient:
    return scripted_client(monkeypatch, script)


def test_limit_sets_the_page_size(listed: TestClient, script: Scripted) -> None:
    page = CropPage([record(1), record(2)], 'more', counts(Total.exact(5)))
    script.page = page
    r = listed.get(f'{P}/crops', params={'limit': 2})
    assert r.status_code == 200, r.text
    assert script.page_calls[-1]['limit'] == 2
    body = r.json()
    assert body['limit'] == 2
    assert len(body['crops']) == 2
    assert body['next_cursor'] == 'more'


def test_limit_is_bounded(listed: TestClient) -> None:
    assert listed.get(f'{P}/crops', params={'limit': 0}).status_code == 422
    assert listed.get(f'{P}/crops', params={'limit': 501}).status_code == 422


def test_default_sort_is_newest_first(listed: TestClient, script: Scripted) -> None:
    assert listed.get(f'{P}/crops').status_code == 200
    assert script.page_calls[-1]['sort_id'] == 'updated_at:desc'
    assert object_sort('updated_at:desc').spec.keys[0].direction == 'desc'


def test_sort_param_is_applied(listed: TestClient, script: Scripted) -> None:
    assert listed.get(f'{P}/crops', params={'sort': 'confidence:asc'}).status_code == 200
    assert script.page_calls[-1]['sort_id'] == 'confidence:asc'
    assert listed.get(f'{P}/crops', params={'sort': 'updated_at'}).status_code == 200
    assert script.page_calls[-1]['sort_id'] == 'updated_at:desc'


@pytest.mark.parametrize('bad', ['nope:asc', 'confidence:sideways', 'pe_embedding'])
def test_unknown_sort_is_400(listed: TestClient, bad: str) -> None:
    r = listed.get(f'{P}/crops', params={'sort': bad})
    assert r.status_code == 400
    assert 'sort' in r.json()['detail']


def test_confidence_band(listed: TestClient, script: Scripted) -> None:
    r = listed.get(f'{P}/crops', params={'conf_min': 0.2, 'conf_max': 0.6})
    assert r.status_code == 200, r.text
    f = script.page_calls[-1]['filter']
    assert (f.conf_min, f.conf_max) == (0.2, 0.6)
    where = item_filter_sql(f, FilterScope()).where
    assert 's.class_confidence >= ' in where
    assert 's.class_confidence <= ' in where
    with pytest.raises(ValueError, match='conf_min'):
        item_filter_sql(ItemFilter(conf_min=0.7, conf_max=0.1), FilterScope())


def test_source_param_is_a_photo_filter_and_the_old_name_is_ignored(
    listed: TestClient, script: Scripted
) -> None:
    """The ingest source is a photo predicate (``tests/storage/test_item_filter_photos.py``);
    ``hdd_source`` is gone."""
    r = listed.get(f'{P}/crops', params={'source': 'disk_a'})
    assert r.status_code == 200, r.text
    assert script.page_calls[-1]['filter'].source == 'disk_a'
    r2 = listed.get(f'{P}/crops', params={'hdd_source': 'disk_a'})
    assert r2.status_code == 200, r2.text
    assert script.page_calls[-1]['filter'].source is None


def test_class_crops_passes_real_defaults(listed: TestClient, script: Scripted) -> None:
    """/classes/{id}/crops calls list_crops directly; unset params must be plain defaults, not
    FastAPI FieldInfo objects reaching the service."""
    r = listed.get(f'{P}/classes/3/crops')
    assert r.status_code == 200, r.text
    call = script.page_calls[-1]
    assert call['filter'].class_id == 3
    assert call['limit'] == 50
    assert call['cursor'] is None
    assert (call['include_test'], call['include_excluded']) == (False, False)
    assert call['sort_id'] == 'updated_at:desc'


def test_diverse_order_honors_k(
    monkeypatch: pytest.MonkeyPatch, fake_os: _RecordingOS, client: TestClient
) -> None:
    fake_os.docs = {f'c{i}': {'crop_id': f'c{i}'} for i in range(6)}
    ids = list(fake_os.docs)
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(len(ids), 8)).astype(np.float32)

    async def _fake_fetch(*_: Any, **__: Any) -> tuple[list[str], np.ndarray, bool]:
        return ids, emb, False

    monkeypatch.setenv('OP_SELECT_DIVERSE_ENABLED', '1')
    monkeypatch.setattr(diverse_order, 'fetch_pool_embeddings', _fake_fetch)
    # what the list hides is read from the record (the database tier's tests)
    monkeypatch.setattr(
        'src.routers.curation.crops_list.hidden_wire',
        AsyncMock(return_value={'test_holdout': 0, 'excluded': 0, 'capped': False}),
    )
    diverse_order._ORDER_CACHE.clear()

    r = client.get(f'{P}/crops', params={'order': 'diverse', 'k': 2})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['method'] == 'diverse'
    assert body['total'] == 2
    assert len(body['crops']) == 2
    assert body['n_pool'] == 6

    r = client.get(f'{P}/crops', params={'order': 'diverse'})
    assert r.json()['total'] == 6
