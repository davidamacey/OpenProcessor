"""The locked folder's PIN, unlock and lock through the real app on the in-memory world (chapter 13,
INTERFACE section 10; L-LK step 2)."""

from __future__ import annotations

import datetime as dt
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest
from _client import HEADERS, cookie_header, set_cookies
from _world import PASSWORD, World

from src.db.repos import account_pin, accounts
from src.services.accounts import pin, rate_limits


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fastapi.testclient import TestClient

pytestmark = pytest.mark.real_auth
GOOD = '482913'
BAD = '000111'


class _Session:
    """What ``person_tx`` yields: nothing, the fakes ignore it."""


@pytest.fixture
def pins(world: World, monkeypatch: pytest.MonkeyPatch) -> World:
    """The PIN statements on the world's dictionaries."""

    @asynccontextmanager
    async def tx(_key: int, _reason: str) -> AsyncIterator[_Session]:
        yield _Session()

    async def set_pin_hash(_s: Any, key: int, hashed: str, _now: dt.datetime) -> None:
        from dataclasses import replace

        world.users[key] = replace(world.users[key], pin_hash=hashed)

    async def open_elevation(_s: Any, key: int, at: dt.datetime, until: dt.datetime) -> None:
        world.sessions[key].update(elevated_at=at, elevated_until=until)

    async def end_user_elevation(_s: Any, user_key: int) -> int:
        shut = 0
        for row in world.sessions.values():
            if row['user_key'] == user_key and row['elevated_until'] is not None:
                row.update(elevated_at=None, elevated_until=None)
                shut += 1
        return shut

    async def end_elevation(_s: Any, key: int) -> None:
        world.sessions[key].update(elevated_at=None, elevated_until=None)

    monkeypatch.setattr(pin, 'person_tx', tx)
    monkeypatch.setattr(account_pin, 'set_pin_hash', set_pin_hash)
    monkeypatch.setattr(account_pin, 'open_elevation', open_elevation)
    monkeypatch.setattr(account_pin, 'end_user_elevation', end_user_elevation)
    monkeypatch.setattr(accounts, 'end_elevation', end_elevation)
    return world


def _login(client: TestClient, email: str) -> dict[str, str]:
    answer = client.post(
        '/curation/auth/login', json={'email': email, 'password': PASSWORD}, headers=HEADERS
    )
    assert answer.status_code == 200, answer.text
    return {**HEADERS, **cookie_header(set_cookies(answer)[0].split(';')[0].split('=', 1)[1])}


def _code(answer: Any) -> str:
    return str(answer.json()['detail']['error'])


def _stale(world: World, key: int) -> None:
    world.sessions[key]['reauth_at'] = dt.datetime.now(dt.UTC) - dt.timedelta(hours=1)


def _fresh(world: World, key: int) -> None:
    world.sessions[key]['reauth_at'] = dt.datetime.now(dt.UTC)


def _set(client: TestClient, headers: dict[str, str], value: str = GOOD) -> Any:
    return client.put('/curation/account/pin', json={'pin': value}, headers=headers)


def _unlock(client: TestClient, headers: dict[str, str], value: str = GOOD) -> Any:
    return client.post('/curation/account/locked/unlock', json={'pin': value}, headers=headers)


def test_setting_the_pin_needs_a_fresh_step_up(client: TestClient, pins: World) -> None:
    person = pins.add_user()
    headers = _login(client, person.email)
    _stale(pins, 1)
    refused = _set(client, headers)
    assert (refused.status_code, _code(refused)) == (403, 'reauth_required')
    assert pins.users[person.user_key].pin_hash is None
    _fresh(pins, 1)
    assert _set(client, headers).status_code == 204
    assert pins.users[person.user_key].pin_hash is not None
    assert pins.users[person.user_key].pin_hash != GOOD
    assert 'pin_set' in pins.kinds()


def test_the_pin_is_six_digits(client: TestClient, pins: World) -> None:
    headers = _login(client, pins.add_user().email)
    for wrong in ('12345', '1234567', 'abcdef', '12 456'):
        assert _set(client, headers, wrong).status_code == 422, wrong


def test_unlocking_without_a_pin_says_to_set_one(client: TestClient, pins: World) -> None:
    headers = _login(client, pins.add_user().email)
    refused = _unlock(client, headers)
    assert (refused.status_code, _code(refused)) == (409, 'pin_not_set')


def test_the_right_pin_opens_the_folder_for_fifteen_minutes(
    client: TestClient, pins: World
) -> None:
    headers = _login(client, pins.add_user().email)
    assert _set(client, headers).status_code == 204
    before = dt.datetime.now(dt.UTC)
    opened = _unlock(client, headers)
    assert opened.status_code == 200, opened.text
    body = opened.json()
    assert body['elevated'] is True
    assert 14 * 60 <= body['seconds_left'] <= 15 * 60
    row = pins.sessions[1]
    assert row['elevated_at'] >= before
    assert row['elevated_until'] - row['elevated_at'] == dt.timedelta(minutes=15)
    assert 'locked_unlocked' in pins.kinds()
    seen = client.get('/curation/auth/session', headers=headers).json()
    assert seen['elevated_until'] is not None


def test_a_wrong_pin_is_refused_and_audited_without_the_pin(
    client: TestClient, pins: World
) -> None:
    headers = _login(client, pins.add_user().email)
    _set(client, headers)
    refused = _unlock(client, headers, BAD)
    assert (refused.status_code, _code(refused)) == (403, 'pin_wrong')
    assert pins.sessions[1]['elevated_until'] is None
    failed = [r for r in pins.audit if r['kind'] == 'pin_failed']
    assert len(failed) == 1
    assert BAD not in repr(pins.audit)
    assert GOOD not in repr(pins.audit)


def test_five_wrong_tries_lock_the_pin_for_fifteen_minutes(client: TestClient, pins: World) -> None:
    headers = _login(client, pins.add_user().email)
    _set(client, headers)
    for _ in range(5):
        assert _code(_unlock(client, headers, BAD)) == 'pin_wrong'
    sixth = _unlock(client, headers, GOOD)
    assert (sixth.status_code, _code(sixth)) == (429, 'too_many_attempts')
    assert int(sixth.headers['retry-after']) > 0
    assert pins.sessions[1]['elevated_until'] is None


def _spread(count: int, person: int) -> None:
    """Fifteen wrong tries over time: clear the 5-in-15 count between batches, as the clock would."""
    import asyncio

    async def clear() -> None:
        await rate_limits.clear('pin_person', str(person))

    asyncio.run(clear())


def test_fifteen_wrong_tries_in_all_need_a_new_sign_in_before_the_right_pin_works(
    client: TestClient, pins: World
) -> None:
    person = pins.add_user()
    headers = _login(client, person.email)
    _set(client, headers)
    for batch in range(3):
        for _ in range(5):
            assert _code(_unlock(client, headers, BAD)) == 'pin_wrong', batch
        _spread(5, person.user_key)
    _stale(pins, 1)
    blocked = _unlock(client, headers, GOOD)
    assert (blocked.status_code, _code(blocked)) == (403, 'pin_wrong')
    assert 'sign in again' in blocked.json()['detail']['message'].lower()
    assert pins.sessions[1]['elevated_until'] is None
    _fresh(pins, 1)
    assert _unlock(client, headers, GOOD).status_code == 200


def test_a_right_pin_forgets_the_wrong_ones(client: TestClient, pins: World) -> None:
    person = pins.add_user()
    headers = _login(client, person.email)
    _set(client, headers)
    for _ in range(4):
        _unlock(client, headers, BAD)
    assert _unlock(client, headers, GOOD).status_code == 200
    for _ in range(5):
        assert _code(_unlock(client, headers, BAD)) == 'pin_wrong'


def test_lock_shuts_the_folder_on_this_session(client: TestClient, pins: World) -> None:
    headers = _login(client, pins.add_user().email)
    _set(client, headers)
    _unlock(client, headers)
    shut = client.post('/curation/account/locked/lock', headers=headers)
    assert shut.status_code == 200
    assert shut.json()['elevated'] is False
    assert pins.sessions[1]['elevated_until'] is None


def test_changing_the_pin_shuts_the_folder_on_every_session(
    client: TestClient, pins: World
) -> None:
    person = pins.add_user()
    first = _login(client, person.email)
    _set(client, first)
    _unlock(client, first)
    second = _login(client, person.email)
    _unlock(client, second)
    assert all(pins.sessions[k]['elevated_until'] is not None for k in (1, 2))
    _fresh(pins, 2)
    assert _set(client, second, '135790').status_code == 204
    assert all(pins.sessions[k]['elevated_until'] is None for k in (1, 2))
    assert _unlock(client, second, GOOD).status_code == 403
    assert _unlock(client, second, '135790').status_code == 200


def test_the_pin_routes_refuse_a_key_and_a_visitor(client: TestClient, pins: World) -> None:
    for method, path in (
        ('put', '/curation/account/pin'),
        ('post', '/curation/account/locked/unlock'),
        ('post', '/curation/account/locked/lock'),
    ):
        answer = getattr(client, method)(path, json={'pin': GOOD}, headers=HEADERS)
        assert answer.status_code == 401, path
