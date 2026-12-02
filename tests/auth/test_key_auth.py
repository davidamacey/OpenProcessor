"""A key in the ``Authorization`` header: the order of ``authenticate`` for keys (INTERFACE section 6)."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

import pytest
from _world import NOW, World

from src.domain.account_records import KeyRecord
from src.domain.api_key_secrets import secret_digest
from src.services.accounts.credentials import parse_api_key


if TYPE_CHECKING:
    from fastapi.testclient import TestClient

pytestmark = pytest.mark.real_auth
SECRET = 'f' * 64
KEY = f'op_abcd1234_{SECRET}'


def _make_key(world: World, user_key: int | None, scopes: list[str], **changes: Any) -> str:
    user = None if user_key is None else world.users[user_key]
    base = KeyRecord(
        key_key=len(world.keys) + 1,
        id=uuid.uuid4(),
        kind='person' if user else 'service',
        service_name=None if user else 'detection-worker',
        project_id=None,
        scopes=scopes,
        last_used_at=None,
        expires_at=None,
        revoked_at=None,
        user_key=user_key,
        user_id=user.id if user else None,
        role=user.role if user else None,
        is_owner=user.is_owner if user else None,
        state=user.state if user else None,
    )
    from dataclasses import replace

    secret = f'{len(world.keys):064x}'
    world.keys[secret_digest(secret)] = replace(base, **changes)
    return f'op_abcd1234_{secret}'


def _get(client: TestClient, key: str, path: str) -> Any:
    return client.get(path, headers={'authorization': f'Bearer {key}'})


def test_a_key_is_parsed_by_fixed_length() -> None:
    assert parse_api_key(KEY) == SECRET
    for bad in (
        '',
        'op_short_x',
        f'op_ABCD1234_{SECRET}',
        f'op_abcd1234_{SECRET}0',
        'Bearer',
        f'xx_abcd1234_{SECRET}',
    ):
        assert parse_api_key(bad) is None


def test_a_key_with_the_scope_reaches_its_route_and_one_without_is_403(
    client: TestClient, world: World
) -> None:
    person = world.add_user()
    reader = _make_key(world, person.user_key, ['curation.read'])
    assert _get(client, reader, '/curation/projects').status_code not in (401, 403, 429)
    writer_only = _make_key(world, person.user_key, ['upload'])
    refused = _get(client, writer_only, '/curation/projects')
    assert (refused.status_code, refused.json()['detail']['error']) == (403, 'scope_missing')


def test_an_unknown_revoked_or_expired_key_is_401(client: TestClient, world: World) -> None:
    person = world.add_user()
    revoked = _make_key(world, person.user_key, ['curation.read'], revoked_at=NOW)
    expired = _make_key(
        world, person.user_key, ['curation.read'], expires_at=NOW - dt.timedelta(hours=1)
    )
    for key in (revoked, expired, KEY, 'not even shaped like one'):
        answer = _get(client, key, '/curation/projects')
        assert (answer.status_code, answer.json()['detail']['error']) == (401, 'not_signed_in')


def test_a_key_of_a_person_who_is_not_active_is_refused(client: TestClient, world: World) -> None:
    from dataclasses import replace

    person = world.add_user()
    key = _make_key(world, person.user_key, ['curation.read'])
    world.users[person.user_key] = replace(person, state='disabled')
    world.keys = {d: replace(r, state='disabled') for d, r in world.keys.items()}
    answer = _get(client, key, '/curation/projects')
    assert (answer.status_code, answer.json()['detail']['error']) == (403, 'user_not_active')


def test_a_key_never_reaches_the_account_and_auth_routes_beyond_the_session(
    client: TestClient, world: World
) -> None:
    person = world.add_user(role='admin')
    key = _make_key(world, person.user_key, ['admin', 'curation.read'])
    for path in ('/curation/auth/admin_check', '/curation/auth/status/../logout'):
        assert _get(client, key, path).status_code in (403, 404, 405)
    assert (
        _get(client, key, '/curation/auth/admin_check').json()['detail']['error'] == 'scope_missing'
    )


def test_a_service_key_with_events_publish_reaches_only_the_publish_route(
    client: TestClient, world: World
) -> None:
    key = _make_key(world, None, ['events.publish'])
    assert _get(client, key, '/curation/projects').status_code == 403


def test_sixty_failed_keys_from_one_address_are_a_429(client: TestClient, world: World) -> None:
    last = None
    for _ in range(61):
        last = _get(client, KEY, '/curation/projects')
    assert last is not None
    assert (last.status_code, last.json()['detail']['error']) == (429, 'too_many_attempts')
    assert 'rate_limited' in world.kinds()


def test_last_used_is_written_at_most_every_five_minutes(client: TestClient, world: World) -> None:
    # the moment of the test, not ``NOW`` (taken when the module was imported: by the time a long run
    # reaches this test it is more than five minutes old, and the key would count as stale)
    now = dt.datetime.now(dt.UTC)
    person = world.add_user()
    key = _make_key(world, person.user_key, ['curation.read'], last_used_at=now)
    _get(client, key, '/curation/projects')
    assert world.touches == 0
    stale = _make_key(
        world, person.user_key, ['curation.read'], last_used_at=now - dt.timedelta(minutes=6)
    )
    _get(client, stale, '/curation/projects')
    assert world.touches == 1
