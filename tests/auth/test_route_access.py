"""Every route of the app is in exactly one access class (chapter 13, INTERFACE section 6).

The walk reads ``app.routes`` the way FastAPI 0.165 lays it out (``iter_route_contexts``): included
routers, plain ``Route`` entries such as ``/openapi.json`` and ``Mount`` entries such as
``/docs-assets``. A route added without a class fails here; the app itself answers an unclassified
route as ``admin``.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI, Request
from fastapi.routing import iter_route_contexts
from fastapi.testclient import TestClient

from src.core.auth import AccessRules, install_account_access, request_class
from src.domain.access import CLASS_SCOPES, PUBLIC_ROUTES, ROUTE_CLASSES, SCOPES
from src.main import app
from src.routers._access import PREFIX_ACCESS, ROUTE_ACCESS, required_scope, route_class


def _methods(ctx: object) -> list[str]:
    methods = getattr(ctx, 'methods', None)
    return sorted(methods) if methods else ['GET']  # a Mount answers every method; read it as GET


def _all_routes() -> list[tuple[str, str]]:
    return [
        (method, ctx.path)
        for ctx in iter_route_contexts(app.routes)
        if ctx.path
        for method in _methods(ctx)
    ]


def test_every_route_has_a_class() -> None:
    unclassified = [(m, p) for m, p in _all_routes() if route_class(m, p) is None]
    assert unclassified == []


def test_the_walk_sees_the_plain_route_and_the_mount() -> None:
    paths = {path for _method, path in _all_routes()}
    assert '/openapi.json' in paths
    assert '/docs-assets' in paths


def test_a_route_nobody_classified_is_found() -> None:
    assert route_class('GET', '/brand/new/route') is None
    assert route_class('GET', '/curation/account/anything') is None


def test_every_class_is_one_of_the_closed_list() -> None:
    assert set(ROUTE_ACCESS.values()) <= set(ROUTE_CLASSES)
    assert {klass for _prefix, klass in PREFIX_ACCESS} <= set(ROUTE_CLASSES)


def test_the_public_routes_are_exactly_the_listed_ones() -> None:
    public = {(m, p) for m, p in _all_routes() if route_class(m, p) == 'public'}
    listed = set(PUBLIC_ROUTES)
    assert public - listed == {('GET', '/docs-assets')}
    # a listed route that exists is public; ones a later lane adds are not in the app yet
    existing = set(_all_routes())
    assert listed & existing <= public


def test_no_entry_names_a_route_that_does_not_exist() -> None:
    existing = set(_all_routes())
    stale = [key for key in ROUTE_ACCESS if key not in existing and key not in set(PUBLIC_ROUTES)]
    assert stale == []
    paths = [p for _m, p in existing]
    for prefix, _klass in PREFIX_ACCESS:
        assert any(p == prefix or p.startswith(prefix.rstrip('/') + '/') for p in paths), prefix


@pytest.mark.parametrize(
    ('method', 'path', 'klass'),
    [
        ('GET', '/live', 'public'),
        ('GET', '/metrics', 'public'),
        ('GET', '/health/pe_text', 'admin'),
        ('GET', '/connection_pool_info', 'admin'),
        ('GET', '/openapi.json', 'user'),
        ('GET', '/docs', 'user'),
        ('POST', '/detect', 'inference'),
        ('POST', '/v1/embed/text', 'inference'),
        ('POST', '/faces/recognize', 'inference'),
        ('POST', '/faces/search', 'member'),
        ('POST', '/v1/faces/identify', 'member'),
        ('POST', '/search/text', 'member'),
        ('GET', '/persons', 'member'),
        ('POST', '/models/upload', 'admin'),
        ('GET', '/models/', 'user'),
        ('GET', '/curation/projects', 'user'),
        ('POST', '/curation/projects/{project}/archive', 'user'),
        ('GET', '/curation/projects/{project}/library/photos', 'member'),
        ('POST', '/curation/projects/{project}/events/publish', 'member'),
        ('PUT', '/curation/vlm/endpoints/{name}', 'admin'),
        ('GET', '/curation/vlm/endpoints/{name}', 'user'),
        ('POST', '/internal/ingest/v1/uploaded', 'internal'),
        ('HEAD', '/live', 'public'),
    ],
)
def test_classes_of_known_routes(method: str, path: str, klass: str) -> None:
    assert route_class(method, path) == klass


@pytest.mark.parametrize(
    ('klass', 'method', 'path', 'scope'),
    [
        ('public', 'GET', '/live', None),
        ('session', 'POST', '/curation/auth/logout', None),
        ('admin', 'GET', '/jobs', 'admin'),
        ('inference', 'POST', '/detect', 'inference'),
        ('internal', 'POST', '/internal/ingest/v1/uploaded', 'upload'),
        ('user', 'GET', '/curation/projects', 'curation.read'),
        ('user', 'POST', '/curation/projects', 'curation.write'),
        ('member', 'GET', '/curation/projects/{project}/library/photos', 'library.read'),
        ('member', 'HEAD', '/curation/projects/{project}/library/photos', 'library.read'),
        ('member', 'POST', '/curation/projects/{project}/library/trash', 'library.write'),
        ('member', 'GET', '/curation/projects/{project}/crops', 'curation.read'),
        ('member', 'PUT', '/curation/projects/{project}/settings', 'curation.write'),
        ('member', 'POST', '/curation/projects/{project}/events/publish', 'events.publish'),
    ],
)
def test_scope_a_key_needs(klass: str, method: str, path: str, scope: str | None) -> None:
    assert required_scope(klass, method, path) == scope  # type: ignore[arg-type]


def test_every_scope_a_class_names_is_a_real_scope() -> None:
    assert {s for scopes in CLASS_SCOPES.values() for s in scopes} <= set(SCOPES)


def test_an_unclassified_route_is_closed_not_open() -> None:
    probe = FastAPI()
    install_account_access(probe, AccessRules(route_class, required_scope))

    @probe.get('/brand/new/route')
    async def new_route(request: Request) -> list[str]:
        return list(request_class(request))

    with TestClient(probe) as client:
        answer = client.get('/brand/new/route')
    assert answer.json() == ['admin', '/brand/new/route']


def test_an_app_without_the_table_closes_every_route() -> None:
    probe = FastAPI()

    @probe.get('/live')
    async def live(request: Request) -> list[str]:
        return list(request_class(request))

    with TestClient(probe) as client:
        assert client.get('/live').json() == ['admin', '/live']
