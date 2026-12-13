"""Who may call each route of a link (chapter 15, lane L-SL): the classes, the least roles and the cross-site rule.

Offline. The route tables are read as the app reads them; a probe app mounts the real visitor router behind the
real ``authenticate`` with the services replaced, so what is proved is the wiring: the two public POSTs answer a
cross-site page with 403 before any service runs, a person's session cookie is no visitor's cookie, and a request
with no cookie never reaches a database statement.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.routing import iter_route_contexts
from fastapi.testclient import TestClient

from src.core import client_ip, csrf
from src.core.auth import AccessRules, authenticate, install_account_access
from src.core.error_handlers import request_rejected_response
from src.core.exceptions import RequestRejectedError
from src.domain.share_roles import ROUTE_ROLES, VISITOR
from src.domain.share_words import (
    LINK_PASSWORD_WRONG_WORDS,
    SHARE_NOT_FOUND_WORDS,
    link_cookie_name,
)
from src.routers._access import ROUTE_ACCESS, required_scope, route_class
from src.routers.curation.sharing import link as link_router
from src.services.accounts import credentials as account_credentials
from src.services.sharing import credentials, link_access


LINK_ID = uuid.uuid4()
PUBLIC_POSTS = (('POST', '/curation/s/open'), ('POST', '/curation/s/{link_id}/password'))
LINK_ROUTES = (
    ('PUT', '/curation/s/{link_id}/me'),
    ('GET', '/curation/s/{link_id}'),
    ('GET', '/curation/s/{link_id}/photos'),
    ('GET', '/curation/s/{link_id}/photos/{image_id}'),
    ('GET', '/curation/s/{link_id}/photos/{image_id}/thumbnail'),
    ('GET', '/curation/s/{link_id}/photos/{image_id}/preview'),
    ('GET', '/curation/s/{link_id}/photos/{image_id}/full'),
    ('GET', '/curation/s/{link_id}/photos/{image_id}/download'),
    ('GET', '/curation/s/{link_id}/videos/{image_id}/playback'),
    ('GET', '/curation/s/{link_id}/videos/{image_id}/file'),
    ('GET', '/curation/s/{link_id}/videos/{image_id}/download'),
    ('POST', '/curation/s/{link_id}/zip'),
    ('GET', '/curation/s/{link_id}/zip/{export_id}'),
    ('GET', '/curation/s/{link_id}/zip/{export_id}/file'),
)


def test_the_two_public_posts_are_public_and_every_other_visitor_route_is_a_link_route() -> None:
    for method, path in PUBLIC_POSTS:
        assert route_class(method, path) == 'public', path
    for method, path in LINK_ROUTES:
        assert route_class(method, path) == 'link', path
        assert ROUTE_ROLES[(method, path)] == VISITOR, path
        assert required_scope('link', method, path) is None
    assert all(ROUTE_ACCESS.get(r) is None or route_class(*r) == 'public' for r in PUBLIC_POSTS)


def test_the_visitor_router_has_exactly_these_routes() -> None:
    probe = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    probe.include_router(link_router.router, prefix='/curation')
    found = {
        (method, ctx.path)
        for ctx in iter_route_contexts(probe.routes)
        for method in sorted(getattr(ctx, 'methods', None) or ())
        if method != 'HEAD'
    }
    assert found == set(PUBLIC_POSTS) | set(LINK_ROUTES)


def test_the_cross_site_rule_judges_the_two_public_posts() -> None:
    for method, path in PUBLIC_POSTS:
        assert csrf.is_public_auth_post('public', method, path)
        assert csrf.csrf_applies(method, has_cookie=False, public_auth_post=True)
    assert not csrf.is_public_auth_post('public', 'GET', '/curation/s/open')
    assert not csrf.is_public_auth_post(
        'public', 'POST', '/curation/notifications/unsubscribe/{token}'
    )


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The services are recorders; a database statement of either credentials module is refused."""
    calls: list[str] = []

    def refuse(reason: str = '') -> Any:
        raise AssertionError('a database statement was run: ' + reason)

    async def open_link(*_a: Any, **_k: Any) -> Any:
        calls.append('open')
        raise RequestRejectedError(
            404, {'error': 'share_not_found', 'message': SHARE_NOT_FOUND_WORDS}
        )

    async def nobody_is_pending() -> bool:
        return False

    monkeypatch.setattr(credentials, '_tx', refuse)
    monkeypatch.setattr(account_credentials, 'credential_tx', refuse)
    monkeypatch.setattr(account_credentials, 'owner_is_pending', nobody_is_pending)
    monkeypatch.setattr(link_access, 'open_link', open_link)
    monkeypatch.setattr(client_ip._RESOLVED, 'addresses', frozenset())
    monkeypatch.setattr(client_ip, '_resolve', lambda _names: frozenset())
    return calls


@pytest.fixture
def client(served: list[str]) -> TestClient:
    app = FastAPI(dependencies=[Depends(authenticate)])
    install_account_access(app, AccessRules(route_class=route_class, required_scope=required_scope))
    app.exception_handler(RequestRejectedError)(request_rejected_response)
    app.include_router(link_router.router, prefix='/curation')
    return TestClient(app, raise_server_exceptions=False)


OPEN = {'key': 'k' * 43}


def test_a_cross_site_page_cannot_open_a_link(client: TestClient, served: list[str]) -> None:
    for headers in (
        {'sec-fetch-site': 'cross-site'},
        {'origin': 'https://evil.example'},
        {},  # neither header: refused
    ):
        answer = client.post('/curation/s/open', json=OPEN, headers=headers)
        assert answer.status_code == 403, headers
        assert answer.json()['detail']['error'] == 'csrf_origin_mismatch'
    assert served == []


def test_a_same_origin_page_reaches_the_service(client: TestClient, served: list[str]) -> None:
    answer = client.post('/curation/s/open', json=OPEN, headers={'sec-fetch-site': 'same-origin'})
    assert answer.status_code == 404
    assert answer.json()['detail']['error'] == 'share_not_found'
    assert served == ['open']


def test_a_wrong_password_is_a_403_with_its_own_code_and_a_lock_stays_a_429(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    refusals: list[Exception] = [
        link_access.WrongPasswordError(),
        link_access.LinkLockedError(retry_after=42),
    ]

    async def refuse(*_a: Any, **_k: Any) -> Any:
        raise refusals.pop(0)

    monkeypatch.setattr(link_access, 'accept_password', refuse)
    headers = {'cookie': f'{link_cookie_name(str(LINK_ID))}=t', 'sec-fetch-site': 'same-origin'}
    wrong = client.post(f'/curation/s/{LINK_ID}/password', json={'password': 'x'}, headers=headers)
    assert wrong.status_code == 403
    assert wrong.json()['detail'] == {
        'error': 'share_password_wrong',
        'message': LINK_PASSWORD_WRONG_WORDS,
    }
    locked = client.post(f'/curation/s/{LINK_ID}/password', json={'password': 'x'}, headers=headers)
    assert (locked.status_code, locked.headers['retry-after']) == (429, '42')
    assert locked.json()['detail']['error'] == 'share_password_locked'


def test_a_cross_site_page_cannot_give_a_password_or_a_name(
    client: TestClient, served: list[str]
) -> None:
    cookie = {'cookie': f'{link_cookie_name(str(LINK_ID))}=t', 'sec-fetch-site': 'cross-site'}
    password = client.post(
        f'/curation/s/{LINK_ID}/password', json={'password': 'x'}, headers=cookie
    )
    name = client.put(f'/curation/s/{LINK_ID}/me', json={'name': 'Gran'}, headers=cookie)
    for answer in (password, name):
        assert answer.status_code == 403
        assert answer.json()['detail']['error'] == 'csrf_origin_mismatch'


def test_a_visitor_route_with_no_cookie_or_a_persons_session_is_the_one_404_with_no_lookup(
    client: TestClient,
) -> None:
    for method, path in LINK_ROUTES:
        url = path.format(link_id=LINK_ID, image_id=uuid.uuid4(), export_id=uuid.uuid4())
        bare = client.request(method, url)
        signed_in = client.request(
            method, url, headers={'cookie': '__Host-op_session=a-persons-session'}
        )
        for answer in (bare, signed_in):
            assert answer.status_code == 404, (method, path)
            assert answer.json()['detail']['error'] == 'share_not_found'
    assert bare.json() == signed_in.json()
