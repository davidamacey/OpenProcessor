"""A person's API keys through the real app: make, list, revoke (chapter 13 INTERFACE sections 6 and 8)."""

from __future__ import annotations

import datetime as dt
import logging
import re
from typing import TYPE_CHECKING, Any

import pytest
from _client import HEADERS, cookie_header
from _key_store import KeyStore, install
from _keys import bearer
from _world import NOW, PASSWORD, World

from src.db.session import Actor
from src.domain.access import SESSION_COOKIE
from src.services.accounts import api_keys as service


if TYPE_CHECKING:
    from fastapi.testclient import TestClient

pytestmark = pytest.mark.real_auth
KEYS = '/curation/account/api_keys'
SECRET_SHAPE = re.compile(r'^op_[a-z0-9]{8}_[0-9a-f]{64}$')


@pytest.fixture
def store(world: World, monkeypatch: pytest.MonkeyPatch) -> KeyStore:
    state = KeyStore(world)
    install(state, monkeypatch)
    return state


def _sign_in(client: TestClient, world: World, **user: Any) -> tuple[dict[str, str], int]:
    person = world.add_user(**user)
    answer = client.post(
        '/curation/auth/login', json={'email': person.email, 'password': PASSWORD}, headers=HEADERS
    )
    token = answer.cookies.get(SESSION_COOKIE)
    assert token is not None
    return {**cookie_header(token), **HEADERS}, person.user_key


def _make(client: TestClient, headers: dict[str, str], **body: Any) -> Any:
    return client.post(
        KEYS, json={'name': 'script', 'scopes': ['curation.read'], **body}, headers=headers
    )


def test_a_created_key_returns_its_secret_once_and_is_stored_as_a_hash(
    client: TestClient, world: World, store: KeyStore
) -> None:
    headers, _ = _sign_in(client, world)
    made = _make(client, headers)
    assert made.status_code == 201, made.text
    secret = made.json()['secret']
    assert SECRET_SHAPE.match(secret)
    assert made.json()['key']['prefix'] == secret.split('_')[1]
    assert made.json()['warning']
    listed = client.get(KEYS, headers=headers)
    assert listed.status_code == 200
    assert secret not in listed.text
    assert secret.rsplit('_', 1)[1] not in listed.text
    stored = next(iter(store.rows.values()))
    assert secret.encode() not in repr(stored).encode()
    assert len(stored['digest']) == 32


def test_a_persons_key_functions_run_as_that_person_never_as_the_system(
    client: TestClient, world: World, store: KeyStore
) -> None:
    """The account policies then apply to the transaction (the person's own rows only), instead of a
    system transaction held in check by a filter in the statement."""
    headers, user_key = _sign_in(client, world)
    made = _make(client, headers)
    key_id = made.json()['key']['key_id']
    assert client.get(KEYS, headers=headers).status_code == 200
    assert client.delete(f'{KEYS}/{key_id}', headers=headers).status_code == 204
    assert len(store.actors) == 3
    assert store.actors == [Actor('user', user_key)] * 3


def test_the_secret_is_never_logged_or_audited(
    client: TestClient, world: World, store: KeyStore, caplog: pytest.LogCaptureFixture
) -> None:
    headers, _ = _sign_in(client, world)
    with caplog.at_level(logging.DEBUG):
        secret = _make(client, headers).json()['secret']
        client.get(KEYS, headers=headers)
        client.get('/curation/auth/session', headers=bearer(secret))
    everything = caplog.text + repr(world.audit)
    assert secret not in everything
    assert secret.rsplit('_', 1)[1] not in everything
    assert 'api_key_created' in world.kinds()


def test_a_made_key_authenticates_with_exactly_its_scopes(
    client: TestClient, world: World, store: KeyStore
) -> None:
    headers, _ = _sign_in(client, world)
    secret = _make(client, headers, scopes=['curation.read']).json()['secret']
    me = client.get('/curation/auth/session', headers=bearer(secret))
    assert (me.status_code, me.json()['kind'], me.json()['scopes']) == (
        200,
        'key',
        ['curation.read'],
    )
    refused = client.get(KEYS, headers=bearer(secret))
    assert (refused.status_code, refused.json()['detail']['error']) == (403, 'scope_missing')
    assert (
        client.post(
            KEYS, json={'name': 'x', 'scopes': ['library.read']}, headers=bearer(secret)
        ).status_code
        == 403
    )


@pytest.mark.parametrize(
    ('role', 'scopes', 'allowed'),
    [
        ('user', ['admin'], False),
        ('user', ['events.publish'], False),
        ('admin', ['events.publish'], False),
        ('admin', ['admin', 'library.read'], True),
        ('user', ['library.read', 'upload', 'curation.write', 'inference'], True),
    ],
)
def test_scopes_are_checked_against_the_role(
    client: TestClient, world: World, store: KeyStore, role: str, scopes: list[str], allowed: bool
) -> None:
    headers, _ = _sign_in(client, world, role=role)
    made = _make(client, headers, scopes=scopes)
    if allowed:
        assert made.status_code == 201, made.text
        assert made.json()['key']['scopes'] == scopes
    else:
        assert (made.status_code, made.json()['detail']['error']) == (422, 'validation_failed')
        assert not store.rows


def test_a_key_may_be_limited_to_a_library_the_person_owns(
    client: TestClient, world: World, store: KeyStore
) -> None:
    headers, user = _sign_in(client, world)
    mine = store.add_library(user, 'Holiday')
    other = store.add_library(user + 1000, 'Theirs')
    made = _make(client, headers, project_id=str(mine))
    assert made.status_code == 201
    assert made.json()['key']['project_name'] == 'Holiday'
    assert store.rows[1]['project_id'] == mine
    refused = _make(client, headers, project_id=str(other))
    assert (refused.status_code, refused.json()['detail']['error']) == (404, 'project_not_found')
    unknown = _make(client, headers, project_id='not-a-uuid')
    assert unknown.status_code == 404


def test_an_expiry_must_be_a_future_time_with_a_zone(
    client: TestClient, world: World, store: KeyStore
) -> None:
    headers, _ = _sign_in(client, world)
    for bad in ('2020-01-01T00:00:00Z', '2099-01-01T00:00:00', 'tomorrow'):
        refused = _make(client, headers, expires_at=bad)
        assert (refused.status_code, refused.json()['detail']['error']) == (
            422,
            'validation_failed',
        )
    future = (NOW + dt.timedelta(days=30)).isoformat()
    made = _make(client, headers, expires_at=future)
    assert made.status_code == 201
    assert made.json()['key']['expires_at'] is not None
    assert made.json()['key']['state'] == 'active'


def test_making_a_key_needs_a_fresh_step_up(
    client: TestClient, world: World, store: KeyStore
) -> None:
    headers, _ = _sign_in(client, world)
    for row in world.sessions.values():
        row['reauth_at'] = NOW - dt.timedelta(minutes=11)
    refused = _make(client, headers)
    assert (refused.status_code, refused.json()['detail']['error']) == (403, 'reauth_required')
    assert not store.rows
    assert client.get(KEYS, headers=headers).status_code == 200


def test_a_person_lists_only_their_own_keys_and_revokes_only_their_own(
    client: TestClient, world: World, store: KeyStore
) -> None:
    mine, _ = _sign_in(client, world)
    theirs, _ = _sign_in(client, world)
    secret = _make(client, mine).json()['secret']
    their_key = _make(client, theirs, name='theirs').json()['key']['key_id']
    assert [k['name'] for k in client.get(KEYS, headers=mine).json()['keys']] == ['script']
    gone = client.delete(f'{KEYS}/{their_key}', headers=mine)
    assert (gone.status_code, gone.json()['detail']['error']) == (404, 'not_found')
    assert client.get('/curation/auth/session', headers=bearer(secret)).status_code == 200
    assert [k['name'] for k in client.get(KEYS, headers=theirs).json()['keys']] == ['theirs']


def test_a_revoked_key_stops_working_leaves_the_list_and_is_audited(
    client: TestClient, world: World, store: KeyStore
) -> None:
    headers, _ = _sign_in(client, world)
    made = _make(client, headers).json()
    key_id = made['key']['key_id']
    assert client.get('/curation/auth/session', headers=bearer(made['secret'])).status_code == 200
    assert client.delete(f'{KEYS}/{key_id}', headers=headers).status_code == 204
    assert client.get('/curation/auth/session', headers=bearer(made['secret'])).status_code == 401
    assert client.get(KEYS, headers=headers).json()['keys'] == []
    again = client.delete(f'{KEYS}/{key_id}', headers=headers)
    assert (again.status_code, again.json()['detail']['error']) == (404, 'not_found')
    assert world.kinds().count('api_key_revoked') == 1
    assert key_id in repr(world.audit)


def test_the_list_is_paged_newest_first_and_serves_its_options(
    client: TestClient, world: World, store: KeyStore
) -> None:
    headers, user = _sign_in(client, world)
    store.add_library(user, 'Holiday')
    for n in range(3):
        _make(client, headers, name=f'key {n}')
    first = client.get(KEYS, params={'limit': 2}, headers=headers).json()
    assert [k['name'] for k in first['keys']] == ['key 2', 'key 1']
    assert first['next_cursor'] is not None
    last = client.get(
        KEYS, params={'limit': 2, 'cursor': first['next_cursor']}, headers=headers
    ).json()
    assert [k['name'] for k in last['keys']] == ['key 0']
    assert last['next_cursor'] is None
    assert [o['scope'] for o in first['scope_options']] == [
        'library.read',
        'library.write',
        'upload',
        'curation.read',
        'curation.write',
        'inference',
    ]
    assert first['library_options'] == [
        {'value': str(next(iter(store.libraries))), 'label': 'Holiday'}
    ]
    bad = client.get(KEYS, params={'cursor': 'garbage'}, headers=headers)
    assert (bad.status_code, bad.json()['detail']['error']) == (400, 'cursor_invalid')


def test_an_admin_is_offered_the_admin_scope_and_no_one_events_publish(
    client: TestClient, world: World, store: KeyStore
) -> None:
    headers, _ = _sign_in(client, world, role='admin')
    offered = [o['scope'] for o in client.get(KEYS, headers=headers).json()['scope_options']]
    assert 'admin' in offered
    assert 'events.publish' not in offered


def test_a_person_may_hold_only_so_many_keys(
    client: TestClient, world: World, store: KeyStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service, 'MAX_KEYS_PER_PERSON', 2)
    headers, _ = _sign_in(client, world)
    assert _make(client, headers).status_code == 201
    assert _make(client, headers).status_code == 201
    refused = _make(client, headers)
    assert (refused.status_code, refused.json()['detail']['error']) == (409, 'validation_failed')


def test_each_secret_is_new_and_its_prefix_is_lowercase_letters_and_digits() -> None:
    made = [service.new_secret() for _ in range(200)]
    assert len({m.raw for m in made}) == 200
    assert all(SECRET_SHAPE.match(m.raw) for m in made)
