"""``DELETE /curation/auth/device/key``: the key that signed the request ends itself, and nothing else.

A phone signs out with it when there is no device row to forget (it left its library with ``keep_key``, or
never registered). Through the real app and its ``authenticate``; the key statements are the in-memory
stand-ins of ``_key_store.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _client import HEADERS, cookie_header
from _key_store import KeyStore, install
from _keys import bearer
from _world import PASSWORD, World

from src.domain.access import SESSION_COOKIE


if TYPE_CHECKING:
    from fastapi.testclient import TestClient

pytestmark = pytest.mark.real_auth
END = '/curation/auth/device/key'
SESSION = '/curation/auth/session'
PHONE_SCOPES = ['library.read', 'library.write', 'upload', 'curation.read']


@pytest.fixture
def store(world: World, monkeypatch: pytest.MonkeyPatch) -> KeyStore:
    state = KeyStore(world)
    install(state, monkeypatch)
    return state


def _sign_in(client: TestClient, world: World) -> dict[str, str]:
    person = world.add_user()
    answer = client.post(
        '/curation/auth/login', json={'email': person.email, 'password': PASSWORD}, headers=HEADERS
    )
    token = answer.cookies.get(SESSION_COOKIE)
    assert token is not None
    return {**cookie_header(token), **HEADERS}


def _key(client: TestClient, headers: dict[str, str], scopes: list[str]) -> str:
    made = client.post(
        '/curation/account/api_keys', json={'name': 'phone', 'scopes': scopes}, headers=headers
    )
    assert made.status_code == 201, made.text
    client.cookies.clear()
    return made.json()['secret']


def _status(client: TestClient, key: str) -> int:
    return client.get(SESSION, headers=bearer(key)).status_code


def _error(answer: Any) -> tuple[int, str]:
    return answer.status_code, answer.json()['detail']['error']


def _revoked(store: KeyStore) -> list[int]:
    return [k for k, row in store.rows.items() if row['revoked_at'] is not None]


@pytest.mark.parametrize('scopes', [PHONE_SCOPES, ['upload']], ids=['a phone', 'one scope'])
def test_a_key_ends_itself_and_no_other_key(
    client: TestClient, world: World, store: KeyStore, scopes: list[str]
) -> None:
    mine = _sign_in(client, world)
    theirs = _sign_in(client, world)
    phone = _key(client, mine, scopes)
    my_other = _key(client, mine, PHONE_SCOPES)
    their_key = _key(client, theirs, PHONE_SCOPES)

    answer = client.delete(END, headers=bearer(phone))

    assert answer.status_code == 204, answer.text
    assert _status(client, phone) == 401
    assert (_status(client, my_other), _status(client, their_key)) == (200, 200)
    assert len(_revoked(store)) == 1
    assert world.kinds().count('api_key_revoked') == 1
    assert _error(client.delete(END, headers=bearer(phone))) == (401, 'not_signed_in')


def test_a_browser_session_cannot_end_a_key_this_way(
    client: TestClient, world: World, store: KeyStore
) -> None:
    headers = _sign_in(client, world)
    made = client.post(
        '/curation/account/api_keys',
        json={'name': 'phone', 'scopes': PHONE_SCOPES},
        headers=headers,
    )
    assert made.status_code == 201

    assert _error(client.delete(END, headers=headers)) == (403, 'scope_missing')
    assert _revoked(store) == []


@pytest.mark.parametrize('kind', ['service', 'job'])
def test_a_service_or_job_key_cannot_end_itself(
    client: TestClient, world: World, store: KeyStore, kind: str
) -> None:
    from _keys import add_key

    person = None if kind == 'service' else world.add_user().user_key
    key, _record = add_key(world, person, PHONE_SCOPES, kind=kind)

    assert _error(client.delete(END, headers=bearer(key))) == (403, 'scope_missing')
    assert _status(client, key) != 401, 'the key is still live'
    assert 'api_key_revoked' not in world.kinds()


def test_with_no_credential_it_is_401(client: TestClient, store: KeyStore) -> None:
    assert client.delete(END, headers=HEADERS).status_code == 401
    assert _revoked(store) == []
