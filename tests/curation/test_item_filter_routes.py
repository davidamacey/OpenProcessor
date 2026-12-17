"""Every item list, review, stats and cluster route takes the one shared item
filter and builds its query from it."""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from db._research_seed import make_partition, primary_field
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.engine import Engine

from curation.crops_route_fakes import BASE, Scripted, scripted_client
from src.config.curation import CURATION_PREFIX


if TYPE_CHECKING:
    from collections.abc import Iterator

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


def _mounted_app(monkeypatch: pytest.MonkeyPatch, fake_os: _RecordingOS) -> FastAPI:
    from _curation_app import shared_curation_app

    from src.routers.curation import router as curation_router

    return shared_curation_app(curation_router)


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch, fake_os: _RecordingOS) -> FastAPI:
    """The routes with the review rail and the request session stood in (no database)."""
    from curation.review_rail_fakes import serve_review_rail

    app = _mounted_app(monkeypatch, fake_os)
    serve_review_rail(app, monkeypatch)
    return app


@pytest.fixture
def db_app(monkeypatch: pytest.MonkeyPatch, fake_os: _RecordingOS, world: uuid.UUID) -> FastAPI:
    """The routes over the migrated database of ``world``: the request session is a real one."""
    return _mounted_app(monkeypatch, fake_os)


@pytest.fixture
def statements() -> Iterator[list[str]]:
    """Every statement (with its parameters) the app's engines send while the test runs."""
    seen: list[str] = []

    def record(_conn: Any, _cursor: Any, statement: str, parameters: Any, *_a: Any) -> None:
        seen.append(f'{statement} {parameters!r}')

    event.listen(Engine, 'before_cursor_execute', record)
    yield seen
    event.remove(Engine, 'before_cursor_execute', record)


@pytest.fixture(scope='module')
def served_openapi() -> dict[str, Any]:
    """The OpenAPI document of the mounted curation routes. Building it walks every route and is the same
    for every path below; the stand-ins of ``app`` change how a request is answered, not the document."""
    from _curation_app import shared_openapi

    from src.routers.curation import router as curation_router

    return shared_openapi(curation_router)


@pytest.mark.parametrize('path', FILTERED_ROUTES)
def test_openapi_declares_the_shared_filter_on_the_route(
    served_openapi: dict[str, Any], path: str
) -> None:
    spec = served_openapi
    operation = spec['paths'][f'{CURATION_PREFIX}/projects/{{project}}{path}']['get']
    declared = {p['name'] for p in operation['parameters']}
    assert declared >= SHARED_PARAMS, sorted(SHARED_PARAMS - declared)


def _serve_a_partition(pg_env: Any, project: uuid.UUID) -> None:
    """The project serves an (empty) item partition: the card read is then reached, and with it the
    SQL of the item filter; with none served the list answers empty before any card is read."""
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        part = make_partition(conn, project)
        conn.execute(
            'INSERT INTO cluster_activations (project_id, target, level, embedding_field, '
            "serving_partition_id, updated_by) VALUES (%s, 'item', 'class', %s, %s, 'test')",
            (project, primary_field(conn, project), part),
        )


PARAMS = {
    'class_name': 'hot dog',
    'min_area': '0.25',
    'embedding_state': 'failed',
    'origin': 'import',
    'review_status': 'validated',
}


def _activate_reference_region_profile(project: uuid.UUID) -> None:
    """The project's active region profile is a stored document: the region routes read it from the database."""
    from _region_profile_fixture import REFERENCE_REGION_PROFILE

    from src.services.config_store import documents
    from src.services.config_store.profiles import profile_body

    async def activate() -> None:
        await documents.save_config(
            kind='region_profile',
            name='reference',
            body=profile_body(REFERENCE_REGION_PROFILE),
            expected_revision=None,
            project_id=project,
        )
        await documents.activate(
            axis='detection_profile',
            name='reference',
            revision=1,
            expected_active=None,
            project_id=project,
        )

    asyncio.run(activate())


@pytest.mark.parametrize(
    'path', ['/review/to_label', '/stats/classes', '/stats/dataset', '/clusters', '/regions']
)
@pytest.mark.db
def test_the_filter_reaches_the_query(
    db_app: FastAPI,
    fake_os: _RecordingOS,
    statements: list[str],
    request: pytest.FixtureRequest,
    world: uuid.UUID,
    path: str,
) -> None:
    if path == '/regions':
        _activate_reference_region_profile(world)
    if path == '/clusters':
        _serve_a_partition(request.getfixturevalue('pg_env'), request.getfixturevalue('world'))
    with TestClient(db_app, raise_server_exceptions=False) as client:
        r = client.get(f'{CURATION_PREFIX}/projects/default{path}', params=PARAMS)
    assert r.status_code < 500, r.text
    sent = ' '.join([*fake_os.bodies, *statements])
    # each condition as the search body spells it, or as the record's SQL does
    for spellings in (
        ('hot dog',),
        ('crop_area_norm', 's.area >='),
        ('embedding_state', 'vector_gaps'),
        ('import_ids',),
        ('class_validated',),
    ):
        assert any(spelling in sent for spelling in spellings), (path, spellings)


@pytest.mark.parametrize('path', ['/stats/classes', '/clusters'])
@pytest.mark.db
def test_a_malformed_band_is_a_400(db_app: FastAPI, path: str) -> None:
    with TestClient(db_app, raise_server_exceptions=False) as client:
        r = client.get(
            f'{CURATION_PREFIX}/projects/default{path}',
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


def test_a_malformed_band_on_the_object_list_is_a_400(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Scripted(page=ValueError('min_area (0.9) is greater than max_area (0.1)'))
    r = scripted_client(monkeypatch, script).get(
        f'{BASE}/crops', params={'min_area': '0.9', 'max_area': '0.1'}
    )
    assert r.status_code == 400, r.text
    assert 'min_area' in r.json()['detail']


def test_the_review_catalog_advertises_the_shared_filters(app: FastAPI) -> None:
    with TestClient(app, raise_server_exceptions=False) as client:
        tabs = client.get(f'{CURATION_PREFIX}/projects/default/review/tabs').json()['tabs']
    for tab in tabs:
        assert SHARED_PARAMS - {'max_rank'} <= set(tab['filters']), tab['id']


def test_the_review_catalog_lists_the_face_filters_only_for_a_project_that_stores_the_stage(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    face = {'face_eyes', 'face_smiling', 'min_face_sharpness'}
    url = f'{CURATION_PREFIX}/projects/default/review/tabs'
    with TestClient(app) as client:
        assert not face & set(client.get(url).json()['tabs'][0]['filters'])
    from curation.review_rail_fakes import serve_review_rail

    serve_review_rail(app, monkeypatch, faces=True)
    with TestClient(app) as client:
        assert face <= set(client.get(url).json()['tabs'][0]['filters'])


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
    base = f'{CURATION_PREFIX}/projects/default'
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
        tabs = client.get(f'{CURATION_PREFIX}/projects/default/review/tabs').json()['tabs']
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
