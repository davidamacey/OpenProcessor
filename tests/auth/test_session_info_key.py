"""``GET /curation/auth/session`` for a key: the same route answers a key principal with its own shape
(``kind: key``, no session), and a cookie session still answers with ``kind: session``."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from _client import HEADERS, cookie_header
from _keys import add_key, bearer
from _world import PASSWORD, World

from src.domain.access import SESSION_COOKIE
from src.services.accounts import credentials
from src.services.server_settings.model import UnreadableServerSettingsError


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


def _signed_in(client: TestClient, world: World) -> tuple[int, dict[str, str]]:
    person = world.add_user()
    login = client.post(
        '/curation/auth/login',
        json={'email': person.email, 'password': PASSWORD},
        headers=HEADERS,
    )
    token = login.cookies.get(SESSION_COOKIE)
    assert token is not None
    return person.user_key, cookie_header(token)


def _ways(client: TestClient, headers: dict[str, str]) -> dict[str, dict[str, object]]:
    return {m['method']: m for m in client.get(SESSION, headers=headers).json()['reauth_methods']}


def test_a_person_with_a_password_is_offered_the_password_to_confirm_with(
    client: TestClient, world: World
) -> None:
    """The list was always empty: ten minutes after signing in, "Confirm it is you" had only Cancel."""
    _, headers = _signed_in(client, world)
    ways = _ways(client, headers)
    assert list(ways) == ['password']
    assert (ways['password']['offered'], ways['password']['label']) == (True, 'Password')


def test_only_the_ways_a_person_has_are_offered(
    client: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    key, headers = _signed_in(client, world)

    async def linked(_session: object, _key: int) -> tuple[str, str]:
        return 'https://idp.example.test', 'subject'

    monkeypatch.setattr('src.services.accounts.passkeys.passkeys_offered', lambda _origin: True)
    monkeypatch.setattr('src.db.repos.oidc_flows.linked_subject', linked)
    monkeypatch.setattr('src.services.accounts.oidc.credential_tx', credentials.credential_tx)
    world.users[key] = replace(world.users[key], password_hash=None)
    world.passkeys[key] = 1
    ways = _ways(client, headers)
    assert list(ways) == ['passkey']
    assert ways['passkey']['offered'] is True
    assert ways['passkey']['failure_message']
    world.sign_in_is(oidc_issuer='https://idp.example.test', oidc_client_id='client')
    assert list(_ways(client, headers)) == ['passkey', 'oidc']
    world.sign_in_is(oidc_issuer='https://other.example.test')
    assert list(_ways(client, headers)) == ['passkey']


def test_a_password_confirms_also_where_people_sign_in_another_way(
    client: TestClient, world: World
) -> None:
    """``POST /auth/reauth`` takes the password of whoever has one, so the dialog offers it."""
    _, headers = _signed_in(client, world)
    world.sign_in_is(password_sign_in=False)
    assert _ways(client, headers)['password']['offered'] is True


def test_the_session_is_read_also_while_the_settings_cannot_be(
    client: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, headers = _signed_in(client, world)

    async def unreadable() -> None:
        raise UnreadableServerSettingsError

    monkeypatch.setattr('src.core.sign_in_settings.store.current_sign_in', unreadable)
    assert list(_ways(client, headers)) == ['password']
