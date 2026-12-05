"""Sign-in, sign-out, the session and step-up through the real app (chapter 13 INTERFACE sections 6 and 8)."""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any

import pytest
from _client import HEADERS, cookie_header, set_cookies
from _world import NOW, PASSWORD, World

from src.domain.access import SESSION_ABSOLUTE, SESSION_COOKIE, SESSION_IDLE


if TYPE_CHECKING:
    from fastapi.testclient import TestClient

pytestmark = pytest.mark.real_auth
LOGIN = '/curation/auth/login'


def _login(client: TestClient, email: str, password: str = PASSWORD) -> Any:
    return client.post(LOGIN, json={'email': email, 'password': password}, headers=HEADERS)


def _token(response: Any) -> str:
    return response.cookies.get(SESSION_COOKIE) or _raw_token(set_cookies(response)[0])


def _raw_token(header: str) -> str:
    return header.split(';', 1)[0].split('=', 1)[1]


def test_a_sign_in_sets_the_cookie_with_every_attribute_and_returns_the_session(
    client: TestClient, world: World
) -> None:
    person = world.add_user()
    answer = _login(client, person.email)
    assert answer.status_code == 200
    cookie = set_cookies(answer)[0]
    assert cookie.startswith(f'{SESSION_COOKIE}=')
    for attribute in ('Secure', 'HttpOnly', 'Path=/', 'SameSite=lax'):
        assert attribute in cookie
    assert 'Domain' not in cookie
    max_age = int(cookie.split('Max-Age=')[1].split(';')[0])
    assert abs(max_age - SESSION_ABSOLUTE.total_seconds()) < 5
    body = answer.json()
    assert body['user']['user_id'] == str(person.id)
    assert body['auth_method'] == 'password'
    assert 'admin' not in body['scopes']
    assert body['reauth_until'] is not None
    assert world.kinds() == ['sign_in']


def test_the_database_holds_the_hash_of_the_token_never_the_token(
    client: TestClient, world: World
) -> None:
    person = world.add_user()
    token = _raw_token(set_cookies(_login(client, person.email))[0])
    stored = next(iter(world.sessions.values()))['token_sha256']
    assert stored != token.encode()
    assert len(stored) == 32


def test_every_failure_is_one_answer_and_each_pays_for_a_hash(
    client: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.accounts import passwords

    seen: list[str] = []
    real = passwords._hasher()

    class Spy:
        def verify(self, hashed: str, password: str) -> bool:
            seen.append(hashed)
            return real.verify(hashed, password)

        def hash(self, password: str) -> str:
            return real.hash(password)

        def check_needs_rehash(self, hashed: str) -> bool:
            return real.check_needs_rehash(hashed)

    monkeypatch.setattr(passwords, '_hasher', lambda: Spy())
    person = world.add_user()
    pending = world.add_user(state='pending')
    disabled = world.add_user(state='disabled')
    no_password = world.add_user(password_hash=None)
    attempts = [
        (person.email, 'not the right phrase at all'),
        ('nobody@example.test', PASSWORD),
        (pending.email, PASSWORD),
        (disabled.email, PASSWORD),
        (no_password.email, PASSWORD),
    ]
    answers = [_login(client, email, password) for email, password in attempts]
    assert {a.status_code for a in answers} == {401}
    assert len({a.text for a in answers}) == 1
    assert answers[0].json()['detail']['error'] == 'login_failed'
    assert len(seen) == 5
    assert not any(set_cookies(a) for a in answers)
    assert world.kinds() == ['sign_in_failed'] * 5


def test_a_person_who_must_use_a_passkey_is_refused_a_password(
    client: TestClient, world: World
) -> None:
    person = world.add_user(require_passkey=True)
    world.passkeys[person.user_key] = 1
    answer = _login(client, person.email)
    assert answer.status_code == 401
    assert answer.json()['detail']['error'] == 'passkey_required'


def test_the_sixth_failed_sign_in_of_an_account_is_refused_and_audited(
    client: TestClient, world: World
) -> None:
    person = world.add_user()
    for _ in range(5):
        assert _login(client, person.email, 'a wrong long phrase here').status_code == 401
    refused = _login(client, person.email, PASSWORD)
    assert refused.status_code == 429
    assert refused.json()['detail']['error'] == 'too_many_attempts'
    assert int(refused.headers['retry-after']) >= 1
    assert 'rate_limited' in world.kinds()


def test_a_good_sign_in_clears_the_failures_of_the_account(
    client: TestClient, world: World
) -> None:
    person = world.add_user()
    for _ in range(4):
        _login(client, person.email, 'a wrong long phrase here')
    assert _login(client, person.email).status_code == 200
    for _ in range(4):
        assert _login(client, person.email, 'a wrong long phrase here').status_code == 401


def test_a_limiter_that_cannot_be_reached_closes_sign_in(
    client: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from limits.errors import StorageError

    from src.services.accounts import rate_limits

    class Down:
        async def hit(self, *_a: object, **_k: object) -> bool:
            raise StorageError(ConnectionError('refused'))

        test = clear = hit

    monkeypatch.setattr(rate_limits._Process, 'limiter', Down())
    person = world.add_user()
    answer = _login(client, person.email)
    assert answer.status_code == 503
    assert answer.json()['detail']['error'] == 'rate_limiter_unavailable'
    assert not world.sessions


def _signed_in(client: TestClient, world: World, **user: object) -> tuple[str, int]:
    person = world.add_user(**user)
    return _token(_login(client, person.email)), person.user_key


def test_a_password_sign_in_ends_the_session_it_was_made_with(
    client: TestClient, world: World
) -> None:
    """Session renewal on authentication (OWASP Session Management Cheat Sheet, ASVS 7.2.4): the
    token presented with a sign-in is refused afterwards and the new one answers."""
    person = world.add_user()
    old = _token(_login(client, person.email))
    renewed = client.post(
        LOGIN,
        json={'email': person.email, 'password': PASSWORD},
        headers={**HEADERS, **cookie_header(old)},
    )
    assert renewed.status_code == 200
    new = _raw_token(set_cookies(renewed)[0])
    assert new != old
    refused = client.get('/curation/auth/session', headers=cookie_header(old))
    assert (refused.status_code, refused.json()['detail']['error']) == (401, 'session_expired')
    assert client.get('/curation/auth/session', headers=cookie_header(new)).status_code == 200


def test_a_failed_sign_in_leaves_the_presented_session_alone(
    client: TestClient, world: World
) -> None:
    person = world.add_user()
    old = _token(_login(client, person.email))
    wrong = client.post(
        LOGIN,
        json={'email': person.email, 'password': 'not the password at all'},
        headers={**HEADERS, **cookie_header(old)},
    )
    assert wrong.status_code == 401
    assert client.get('/curation/auth/session', headers=cookie_header(old)).status_code == 200


def test_a_sign_in_with_a_dead_cookie_still_signs_in(client: TestClient, world: World) -> None:
    person = world.add_user()
    again = client.post(
        LOGIN,
        json={'email': person.email, 'password': PASSWORD},
        headers={**HEADERS, **cookie_header('a-token-nobody-issued')},
    )
    assert again.status_code == 200


def test_the_session_route_answers_the_person_and_a_missing_cookie_is_401(
    client: TestClient, world: World
) -> None:
    token, _ = _signed_in(client, world)
    assert client.get('/curation/auth/session').status_code == 401
    answer = client.get('/curation/auth/session', headers=cookie_header(token))
    assert answer.status_code == 200
    assert answer.json()['user']['role'] == 'user'


def test_sign_out_revokes_the_session_and_clears_the_cookie(
    client: TestClient, world: World
) -> None:
    token, _ = _signed_in(client, world)
    out = client.post('/curation/auth/logout', headers={**cookie_header(token), **HEADERS})
    assert out.status_code == 200
    assert out.json() == {'end_session_url': None}
    assert 'Max-Age=0' in set_cookies(out)[0] or 'expires' in set_cookies(out)[0].lower()
    again = client.get('/curation/auth/session', headers=cookie_header(token))
    assert again.status_code == 401
    assert again.json()['detail']['error'] == 'session_expired'
    assert set_cookies(again), 'the dead cookie is cleared'
    assert world.kinds()[-1] == 'sign_out'


@pytest.mark.parametrize(
    'changes',
    [
        {'idle_expires_at': NOW - dt.timedelta(seconds=1)},
        {'expires_at': NOW - dt.timedelta(seconds=1)},
        {'revoked_at': NOW},
    ],
    ids=['idle', 'absolute', 'revoked'],
)
def test_an_ended_session_is_refused_and_its_cookie_cleared(
    client: TestClient, world: World, changes: dict[str, dt.datetime]
) -> None:
    token, _ = _signed_in(client, world)
    next(iter(world.sessions.values())).update(changes)
    answer = client.get('/curation/auth/session', headers=cookie_header(token))
    assert answer.status_code == 401
    assert answer.json()['detail']['error'] == 'session_expired'
    assert set_cookies(answer)


def test_a_disabled_person_s_session_is_refused(client: TestClient, world: World) -> None:
    from dataclasses import replace

    token, key = _signed_in(client, world)
    world.users[key] = replace(world.users[key], state='disabled')
    assert client.get('/curation/auth/session', headers=cookie_header(token)).status_code == 401


def test_idle_expiry_moves_forward_at_most_every_five_minutes(
    client: TestClient, world: World
) -> None:
    token, _ = _signed_in(client, world)
    row = next(iter(world.sessions.values()))
    for _ in range(3):
        client.get('/curation/auth/session', headers=cookie_header(token))
    assert world.touches == 0
    row['last_seen_at'] = NOW - dt.timedelta(minutes=6)
    row['idle_expires_at'] = NOW + dt.timedelta(days=1)
    client.get('/curation/auth/session', headers=cookie_header(token))
    assert world.touches == 1
    assert row['idle_expires_at'] > NOW + SESSION_IDLE - dt.timedelta(minutes=1)


def test_a_failed_throttled_write_never_fails_the_request(
    client: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy.exc import OperationalError

    from src.db.repos import accounts

    token, _ = _signed_in(client, world)
    next(iter(world.sessions.values()))['last_seen_at'] = NOW - dt.timedelta(minutes=6)

    async def read_only(*_a: object, **_k: object) -> bool:
        raise OperationalError(
            'UPDATE', {}, Exception('cannot execute UPDATE in a read-only transaction')
        )

    monkeypatch.setattr(accounts, 'touch_session', read_only)
    assert client.get('/curation/auth/session', headers=cookie_header(token)).status_code == 200


def test_step_up_checks_the_password_rotates_the_token_and_opens_the_window(
    client: TestClient, world: World
) -> None:
    token, _ = _signed_in(client, world)
    headers = {**cookie_header(token), **HEADERS}
    wrong = client.post(
        '/curation/auth/reauth', json={'password': 'not the right phrase'}, headers=headers
    )
    assert wrong.status_code == 401
    right = client.post('/curation/auth/reauth', json={'password': PASSWORD}, headers=headers)
    assert right.status_code == 204
    new_token = _raw_token(set_cookies(right)[0])
    assert new_token != token
    assert client.get('/curation/auth/session', headers=cookie_header(token)).status_code == 401
    info = client.get('/curation/auth/session', headers=cookie_header(new_token)).json()
    assert info['reauth_until'] is not None
    assert world.kinds().count('reauth') == 2


def test_a_cookie_and_a_key_together_are_two_credentials(client: TestClient, world: World) -> None:
    token, _ = _signed_in(client, world)
    answer = client.get(
        '/curation/auth/session',
        headers={**cookie_header(token), 'authorization': 'Bearer op_abcd1234_' + '0' * 64},
    )
    assert answer.status_code == 400
    assert answer.json()['detail']['error'] == 'two_credentials'


def test_a_request_with_no_credential_waits_for_setup_while_the_owner_is_pending(
    client: TestClient, world: World
) -> None:
    world.add_user(is_owner=True, role='admin', state='pending', password_hash=None)
    answer = client.get('/curation/projects')
    assert answer.status_code == 401
    assert answer.json()['detail']['error'] == 'setup_required'


def test_the_admin_check_answers_204_to_an_admin_only(client: TestClient, world: World) -> None:
    admin_token, _ = _signed_in(client, world, role='admin')
    user_token, _ = _signed_in(client, world)
    check = '/curation/auth/admin_check'
    assert client.get(check, headers=cookie_header(admin_token)).status_code == 204
    refused = client.get(check, headers=cookie_header(user_token))
    assert (refused.status_code, refused.json()['detail']['error']) == (403, 'admin_required')
    assert client.get(check).status_code == 401


def test_the_status_route_is_public_and_offers_the_ways_in(
    client: TestClient, world: World
) -> None:
    world.add_user(is_owner=True, role='admin', state='pending', password_hash=None)
    answer = client.get('/curation/auth/status')
    assert answer.status_code == 200
    body = answer.json()
    assert body['setup_required'] is True
    assert [m['method'] for m in body['methods']] == ['password', 'passkey', 'oidc']
    assert body['methods'][0]['offered'] is True
    assert body['methods'][2]['reason_code'] == 'oidc_not_configured'
    assert body['password_min_length'] == 8
    assert [m['label'] for m in body['methods']] == [
        'Sign in',
        'Sign in with a passkey',
        'Sign in with single sign-on',
    ]
    assert (
        body['account_help'] == 'No account yet? Ask the person who runs this server to invite you.'
    )


def test_secret_routes_need_https_when_the_server_is_published_beyond_this_host(
    client: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_BIND_ADDRESS', '0.0.0.0')
    person = world.add_user()
    refused = _login(client, person.email)
    assert (refused.status_code, refused.json()['detail']['error']) == (403, 'https_required')
    assert not world.sessions
    monkeypatch.setenv('OP_BIND_ADDRESS', '127.0.0.1')
    assert _login(client, person.email).status_code == 200
