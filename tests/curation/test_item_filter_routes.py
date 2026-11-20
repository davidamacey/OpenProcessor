"""Every item list, review, stats and cluster route takes the one shared item
filter and builds its query from it."""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.crops_route_fakes import (
    BASE,
    Scripted,
    assert_not_moved,
    refusing_client,
    scripted_client,
)
from src.routers.curation import _common
from src.services.curation import index_bootstrap


SHARED_PARAMS = {
    'class_name',
    'exclude_class_name',
    'conf_min',
    'conf_max',
    'min_area',
    'max_area',
    'max_rank',
    'origin',
    'embedding_state',
    'review_status',
}

# Routes that filter items. The value is why a route is absent from the sweep
# when it has no item filter (kept here so a new list route has to choose).
FILTERED_ROUTES = [
    '/crops',
    '/review/{tab}',
    '/review/{tab}/locate',
    '/search/text',
    '/stats/classes',
    '/stats/dataset',
    '/clusters',
    '/regions',
]


pytest_plugins = ['_records_world']


class _RecordingOS:
    def __init__(self) -> None:
        self.bodies: list[str] = []

    async def search(self, *, index: str, body: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.bodies.append(json.dumps(body))
        return {'hits': {'total': {'value': 0}, 'hits': []}, 'aggregations': {}}

    async def count(self, *, index: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        self.bodies.append(json.dumps(body or {}))
        return {'count': 0}

    async def msearch(self, *, body: list[dict[str, Any]], **_: Any) -> dict[str, Any]:
        self.bodies.append(json.dumps(body))
        return {'responses': [{'hits': {'total': {'value': 0}}} for _ in body[::2]]}

    async def get(self, **_: Any) -> dict[str, Any]:
        return {'found': False}


@pytest.fixture
def fake_os() -> _RecordingOS:
    return _RecordingOS()


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch, fake_os: _RecordingOS) -> FastAPI:
    monkeypatch.setattr(index_bootstrap, '_INDEXES_BOOTSTRAPPED', {'default'})
    from _curation_app import mount_curation_routers

    from curation.review_rail_fakes import serve_review_rail
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake_os
    serve_review_rail(app, monkeypatch)
    return app


@pytest.mark.parametrize('path', FILTERED_ROUTES)
def test_openapi_declares_the_shared_filter_on_the_route(app: FastAPI, path: str) -> None:
    spec = app.openapi()
    operation = spec['paths'][f'{_common.config.api_prefix}/projects/{{project}}{path}']['get']
    declared = {p['name'] for p in operation['parameters']}
    assert declared >= SHARED_PARAMS, sorted(SHARED_PARAMS - declared)


PARAMS = {
    'class_name': 'hot dog',
    'min_area': '0.25',
    'embedding_state': 'failed',
    'origin': 'import',
    'review_status': 'validated',
}


@pytest.mark.parametrize(
    'path', ['/review/to_label', '/stats/classes', '/stats/dataset', '/clusters', '/regions']
)
@pytest.mark.db
@pytest.mark.usefixtures('world')
def test_the_filter_reaches_the_query(
    app: FastAPI, fake_os: _RecordingOS, request: pytest.FixtureRequest, path: str
) -> None:
    if path == '/regions':
        request.getfixturevalue('reference_region_profile')
    with TestClient(app, raise_server_exceptions=False) as client:
        r = client.get(f'{_common.config.api_prefix}/projects/default{path}', params=PARAMS)
    assert r.status_code < 500, r.text
    sent = ' '.join(fake_os.bodies)
    for needle in ('hot dog', 'crop_area_norm', 'embedding_state', 'import_ids', 'class_validated'):
        assert needle in sent, (path, needle)


@pytest.mark.parametrize('path', ['/stats/classes', '/clusters'])
@pytest.mark.db
@pytest.mark.usefixtures('world')
def test_a_malformed_band_is_a_400(app: FastAPI, path: str) -> None:
    from src.core.db_session import get_db

    async def no_database() -> Any:  # the filter is refused before any session is used
        yield None

    app.dependency_overrides[get_db] = no_database
    with TestClient(app, raise_server_exceptions=False) as client:
        r = client.get(
            f'{_common.config.api_prefix}/projects/default{path}',
            params={'min_area': '0.9', 'max_area': '0.1'},
        )
    assert r.status_code == 400, r.text


def test_the_object_list_takes_the_filter_the_other_lists_take(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = Scripted()
    client = scripted_client(monkeypatch, script)
    moved = {
        'class_name': 'hot dog',
        'min_area': '0.25',
        'origin': 'import',
        'review_status': 'validated',
    }
    r = client.get(f'{BASE}/crops', params=moved)
    assert r.status_code == 200, r.text
    asked = script.page_calls[-1]['filter']
    assert asked.class_names == ['hot dog']
    assert asked.min_area == 0.25
    assert asked.origin == ['import']
    assert asked.review_status == ['validated']


def test_the_object_list_refuses_the_filters_whose_family_has_not_moved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = refusing_client(monkeypatch)
    # lane S3 moves the vector states
    assert_not_moved(client, 'vectors', 'embedding_state', embedding_state='failed')


def test_a_malformed_band_on_the_object_list_is_a_400(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Scripted(page=ValueError('min_area (0.9) is greater than max_area (0.1)'))
    r = scripted_client(monkeypatch, script).get(
        f'{BASE}/crops', params={'min_area': '0.9', 'max_area': '0.1'}
    )
    assert r.status_code == 400, r.text
    assert 'min_area' in r.json()['detail']


def test_the_review_catalog_advertises_the_shared_filters(app: FastAPI) -> None:
    with TestClient(app, raise_server_exceptions=False) as client:
        tabs = client.get(f'{_common.config.api_prefix}/projects/default/review/tabs').json()[
            'tabs'
        ]
    for tab in tabs:
        assert SHARED_PARAMS - {'max_rank'} <= set(tab['filters']), tab['id']


def test_every_served_any_option_is_accepted_like_omitting_it(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On the record the queue's whole question is its item filter and extra conjuncts; the Any
    value must build the same ones as omitting the parameter (the rows: tests/db/test_review_routes.py)."""
    from curation.crops_route_fakes import counts
    from src.domain.list_totals import Total
    from src.routers.curation import review as review_route
    from src.services.curation.crop_listing import CropPage
    from src.services.curation.review_listing import review_filter

    asked: list[Any] = []

    async def page(_s: Any, _p: Any, tab: str, filters: Any, **kw: Any) -> CropPage:
        asked.append((review_filter(tab, filters), kw.get('order')))
        return CropPage([], None, counts(Total.exact(0)))

    monkeypatch.setattr(review_route, 'review_page', page)
    monkeypatch.setattr(review_route, 'current_project_id', lambda: uuid.UUID(int=77))
    base = f'{_common.config.api_prefix}/projects/default'
    with TestClient(app, raise_server_exceptions=False) as client:
        tabs = client.get(f'{base}/review/tabs').json()['tabs']
        unset = {
            (tab['id'], s['param']): s['options'][0]['value']
            for tab in tabs
            for s in tab['filter_specs']
            if s['kind'] == 'enum' and s['allows_unset']
        }
        assert {p for _, p in unset} >= {'on_negative_frame'}
        for (tab_id, param), any_value in unset.items():
            path = f'/review/{tab_id}'
            omitted = client.get(f'{base}{path}')
            omitted_asked = list(asked[-1:])
            served = client.get(f'{base}{path}', params={param: any_value})
            assert served.status_code == omitted.status_code, (path, param, served.text)
            assert omitted_asked, path
            assert asked[-1:] == omitted_asked, (path, param)


def test_every_served_any_option_leaves_the_object_list_filter_unchanged(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(app, raise_server_exceptions=False) as client:
        tabs = client.get(f'{_common.config.api_prefix}/projects/default/review/tabs').json()[
            'tabs'
        ]
    unset = {
        s['param']: s['options'][0]['value']
        for tab in tabs
        for s in tab['filter_specs']
        if s['kind'] == 'enum' and s['allows_unset']
    }
    assert 'on_negative_frame' in unset
    script = Scripted()
    listed = scripted_client(monkeypatch, script)
    listed.get(f'{BASE}/crops')
    omitted = script.page_calls[-1]['filter']
    for param, any_value in unset.items():
        served = listed.get(f'{BASE}/crops', params={param: any_value})
        assert served.status_code == 200, (param, served.text)
        assert script.page_calls[-1]['filter'] == omitted, param
