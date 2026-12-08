"""Who may call the front's two upload calls into a shared album (chapter 15, lane L-GU): classes, least roles and
the cross-site rule. Offline.

The front forwards the guest's link cookie or the person's session on each call, and Python authenticates it as any
request. A probe app mounts the real internal router behind the real ``authenticate`` with the share services
replaced, so what is proved is the wiring: a call with no cookie, a person's session on a link call or the cookie of
another link is the one 404 with no database statement, and a cross-site page cannot make the call.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from src.core import client_ip
from src.core.auth import AccessRules, authenticate, install_account_access
from src.core.error_handlers import request_rejected_response
from src.core.exceptions import RequestRejectedError
from src.domain.share_roles import CONTRIBUTOR, ROUTE_ROLES, VISITOR
from src.domain.share_words import link_cookie_name
from src.routers._access import required_scope, route_class
from src.routers.internal import ingest
from src.services.accounts import credentials as account_credentials
from src.services.sharing import credentials


LINK_ID = uuid.uuid4()
OTHER_LINK = uuid.uuid4()
SHARE_ID = uuid.uuid4()
PREFIX = '/internal/ingest/v1'
LINK_CALLS = (f'{PREFIX}/links/{{link_id}}/share_target', f'{PREFIX}/links/{{link_id}}/uploaded')
ALBUM_CALLS = (
    f'{PREFIX}/albums/{{share_id}}/share_target',
    f'{PREFIX}/albums/{{share_id}}/uploaded',
)


def test_a_links_calls_are_link_routes_for_a_visitor_and_an_albums_are_shared_routes_for_a_contributor() -> (
    None
):
    for path in LINK_CALLS:
        assert route_class('POST', path) == 'link', path
        assert ROUTE_ROLES[('POST', path)] == VISITOR, path
        assert required_scope('link', 'POST', path) is None
    for path in ALBUM_CALLS:
        assert route_class('POST', path) == 'shared', path
        assert ROUTE_ROLES[('POST', path)] == CONTRIBUTOR, path
        assert required_scope('shared', 'POST', path) == 'library.write'


def test_the_projects_own_calls_are_still_internal_routes() -> None:
    assert route_class('POST', f'{PREFIX}/uploaded') == 'internal'
    assert route_class('POST', f'{PREFIX}/projects/{{project}}/upload_check') == 'internal'


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Any database statement of either credentials module fails the test; the share services are recorders."""
    calls: list[str] = []

    def refuse(reason: str = '') -> Any:
        raise AssertionError('a database statement was run: ' + reason)

    async def nobody_is_pending() -> bool:
        return False

    monkeypatch.setattr(credentials, '_tx', refuse)
    monkeypatch.setattr(account_credentials, 'credential_tx', refuse)
    monkeypatch.setattr(account_credentials, 'owner_is_pending', nobody_is_pending)
    monkeypatch.setattr(client_ip._RESOLVED, 'addresses', frozenset())
    monkeypatch.setattr(client_ip, '_resolve', lambda _names: frozenset())
    return calls


@pytest.fixture
def client(served: list[str]) -> TestClient:
    app = FastAPI(dependencies=[Depends(authenticate)])
    install_account_access(app, AccessRules(route_class=route_class, required_scope=required_scope))
    app.exception_handler(RequestRejectedError)(request_rejected_response)
    app.include_router(ingest.router)
    return TestClient(app, raise_server_exceptions=False)


def _link_url(path: str, link: uuid.UUID = LINK_ID) -> str:
    return path.format(link_id=link)


def test_a_link_call_with_no_cookie_or_a_persons_session_is_the_one_404_with_no_lookup(
    client: TestClient,
) -> None:
    for path in LINK_CALLS:
        bare = client.post(_link_url(path), json={})
        signed_in = client.post(
            _link_url(path), json={}, headers={'cookie': '__Host-op_session=a-persons-session'}
        )
        other = client.post(
            _link_url(path),
            json={},
            headers={'cookie': f'{link_cookie_name(str(OTHER_LINK))}=t'},
        )
        for answer in (bare, signed_in, other):
            assert answer.status_code == 404, path
            assert answer.json()['detail']['error'] == 'share_not_found'
        assert bare.json() == signed_in.json() == other.json()


def test_a_cross_site_page_cannot_make_a_link_call(client: TestClient) -> None:
    cookie = f'{link_cookie_name(str(LINK_ID))}=t'
    for path in LINK_CALLS:
        for headers in ({'sec-fetch-site': 'cross-site'}, {'origin': 'https://evil.example'}, {}):
            answer = client.post(_link_url(path), json={}, headers={'cookie': cookie, **headers})
            assert answer.status_code == 403, (path, headers)
            assert answer.json()['detail']['error'] == 'csrf_origin_mismatch'


def test_an_album_call_with_no_credential_is_refused_before_any_lookup(client: TestClient) -> None:
    for path in ALBUM_CALLS:
        answer = client.post(path.format(share_id=SHARE_ID), json={})
        assert answer.status_code == 401, path
        assert answer.json()['detail']['error'] == 'not_signed_in'


def test_a_link_cookie_is_no_credential_for_an_album_call(client: TestClient) -> None:
    cookie = {'cookie': f'{link_cookie_name(str(LINK_ID))}=t'}
    for path in ALBUM_CALLS:
        answer = client.post(path.format(share_id=SHARE_ID), json={}, headers=cookie)
        assert answer.status_code == 401, path
