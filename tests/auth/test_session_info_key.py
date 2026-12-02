"""``GET /curation/auth/session`` for a key: the same route answers a key principal with its own shape
(``kind: key``, no session), and a cookie session still answers with ``kind: session``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from _client import HEADERS, cookie_header
from _keys import add_key, bearer
from _world import PASSWORD, World

from src.domain.access import SESSION_COOKIE


if TYPE_CHECKING:
    from fastapi.testclient import TestClient

pytestmark = pytest.mark.real_auth
SESSION = '/curation/auth/session'


def test_a_persons_key_is_answered_with_the_person_and_no_session(
    client: TestClient, world: World
) -> None:
    person = world.add_user(role='user')
    key, _ = add_key(world, person.user_key, ['curation.read', 'library.read'])
    answer = client.get(SESSION, headers=bearer(key))
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert body['kind'] == 'key'
    assert body['user']['user_id'] == str(person.id)
    assert body['scopes'] == ['curation.read', 'library.read']
    assert body['session_id'] is None
    assert body['auth_method'] is None
    assert body['expires_at'] is None
    assert body['idle_expires_at'] is None
    assert body['kind_label']


def test_a_service_key_acts_for_no_person_and_is_refused(client: TestClient, world: World) -> None:
    key, _ = add_key(world, None, ['curation.read'])
    answer = client.get(SESSION, headers=bearer(key))
    assert (answer.status_code, answer.json()['detail']['error']) == (403, 'scope_missing')


def test_a_cookie_session_is_still_kind_session_with_its_session_part(
    client: TestClient, world: World
) -> None:
    person = world.add_user()
    login = client.post(
        '/curation/auth/login',
        json={'email': person.email, 'password': PASSWORD},
        headers=HEADERS,
    )
    token = login.cookies.get(SESSION_COOKIE)
    assert token is not None
    body = client.get(SESSION, headers=cookie_header(token)).json()
    assert body['kind'] == 'session'
    assert body['session_id'] is not None
    assert body['auth_method'] == 'password'
    assert body['expires_at'] is not None
