"""``/curation/account/...`` through the real app on the in-memory world (INTERFACE section 8, L-ADM)."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

import pytest
from _admin_fakes import AdminWorld, install_admin
from _client import HEADERS, cookie_header, set_cookies
from _world import PASSWORD, World

from src.domain.access import SESSION_COOKIE


if TYPE_CHECKING:
    from fastapi.testclient import TestClient

pytestmark = pytest.mark.real_auth
OTHER_PASSWORD = 'another long phrase about cats'
FIREFOX = 'Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Gecko/20100101 Firefox/133.0'


@pytest.fixture
def extra(world: World, monkeypatch: pytest.MonkeyPatch) -> AdminWorld:
    return install_admin(world, monkeypatch)


def _login(client: TestClient, email: str, agent: str = FIREFOX) -> dict[str, str]:
    answer = client.post(
        '/curation/auth/login',
        json={'email': email, 'password': PASSWORD},
        headers={**HEADERS, 'user-agent': agent},
    )
    assert answer.status_code == 200, answer.text
    return {**HEADERS, **cookie_header(set_cookies(answer)[0].split(';')[0].split('=', 1)[1])}


def _stale(world: World, key: int) -> None:
    """The step-up of a session ran out (ten minutes)."""
    world.sessions[key]['reauth_at'] = dt.datetime.now(dt.UTC) - dt.timedelta(hours=1)


def _code(answer: Any) -> str:
    return str(answer.json()['detail']['error'])


def test_the_account_view_names_the_ways_to_sign_in_and_whether_the_email_may_change(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    person = world.add_user()
    answer = client.get('/curation/account', headers=_login(client, person.email))
    assert answer.status_code == 200
    body = answer.json()
    assert body['user']['user_id'] == str(person.id)
    assert body['email_editable'] is True
    assert body['sign_in_methods'] == [{'value': 'password', 'label': 'Email and password'}]
    extra.oidc[person.user_key] = ('https://idp.example.test', 'abc')
    linked = client.get('/curation/account', headers=_login(client, person.email)).json()
    assert linked['email_editable'] is False
    assert [m['value'] for m in linked['sign_in_methods']] == ['password', 'oidc']


def test_every_account_route_needs_a_signed_in_person(client: TestClient) -> None:
    calls = [
        ('get', '/curation/account'),
        ('patch', '/curation/account'),
        ('post', '/curation/account/password'),
        ('get', '/curation/account/sessions'),
        ('post', '/curation/account/sessions/revoke_others'),
        ('delete', '/curation/account/sessions/0192f3a9-0c4e-7a15-8b62-3d9f1a6e4c50'),
        ('get', '/curation/account/activity'),
    ]
    for method, path in calls:
        assert getattr(client, method)(path, headers=HEADERS).status_code == 401, path


def test_a_name_changes_without_step_up_and_the_row_names_the_field(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    person = world.add_user()
    headers = _login(client, person.email)
    _stale(world, 1)
    answer = client.patch('/curation/account', json={'display_name': 'Benny'}, headers=headers)
    assert answer.status_code == 200
    assert answer.json()['user']['display_name'] == 'Benny'
    assert world.audit[-1]['kind'] == 'user_changed'
    assert world.audit[-1]['detail'] == {'fields': ['display_name']}
    assert world.audit[-1]['subject_user_key'] == person.user_key


def test_an_email_change_needs_step_up_and_then_applies(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    person = world.add_user()
    headers = _login(client, person.email)
    _stale(world, 1)
    body = {'email': 'new@example.test'}
    refused = client.patch('/curation/account', json=body, headers=headers)
    assert (refused.status_code, _code(refused)) == (403, 'reauth_required')
    assert world.users[person.user_key].email == person.email
    world.sessions[1]['reauth_at'] = dt.datetime.now(dt.UTC)
    done = client.patch('/curation/account', json=body, headers=headers)
    assert done.status_code == 200
    assert done.json()['user']['email'] == 'new@example.test'
    assert world.audit[-1]['detail'] == {'fields': ['email']}


def test_an_email_another_person_uses_is_refused_with_the_code_the_admin_create_uses(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    """A 200 with the email unchanged would tell the person a change happened when it did not, so the
    answer is the 409 ``email_taken`` of the admin create. Nothing is changed (not the name either), and
    the refusal is audited."""
    person = world.add_user()
    taken = world.add_user(email='taken@example.test')
    headers = _login(client, person.email)
    answer = client.patch(
        '/curation/account',
        json={'email': taken.email, 'display_name': 'Benny'},
        headers=headers,
    )
    assert answer.status_code == 409
    assert answer.json()['detail']['error'] == 'email_taken'
    assert world.users[person.user_key].email == person.email
    assert world.users[person.user_key].display_name == person.display_name
    refused = world.audit[-1]
    assert (refused['kind'], refused['outcome']) == ('user_changed', 'refused')
    assert refused['detail'] == {'fields': ['email']}


def test_a_provider_account_keeps_its_email(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    person = world.add_user()
    extra.oidc[person.user_key] = ('https://idp.example.test', 'abc')
    answer = client.patch(
        '/curation/account', json={'email': 'x@example.test'}, headers=_login(client, person.email)
    )
    assert answer.status_code == 200
    assert world.users[person.user_key].email == person.email
    assert world.audit[-1]['outcome'] == 'refused'


def test_a_password_change_ends_every_other_session_and_closes_the_locked_folder(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    person = world.add_user()
    elsewhere = _login(client, person.email)
    here = _login(client, person.email)
    answer = client.post(
        '/curation/account/password',
        json={'current_password': PASSWORD, 'new_password': OTHER_PASSWORD},
        headers=here,
    )
    assert answer.status_code == 204, answer.text
    assert world.sessions[1]['revoked_reason'] == 'password_changed'
    assert world.sessions[2]['revoked_at'] is None
    assert extra.elevation_ended == [2]
    assert world.users[person.user_key].password_hash != PASSWORD
    assert world.users[person.user_key].password_hash.startswith('$argon2id$')
    assert world.audit[-1]['kind'] == 'password_changed'
    assert world.audit[-1]['detail'] == {'sessions_revoked': 1}
    assert client.get('/curation/account', headers=elsewhere).status_code == 401
    assert client.get('/curation/account', headers=here).status_code == 200


def test_an_eight_character_password_is_accepted_by_the_change_and_then_signs_in(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    person = world.add_user()
    here = _login(client, person.email)
    answer = client.post(
        '/curation/account/password',
        json={'current_password': PASSWORD, 'new_password': 'eight888'},
        headers=here,
    )
    assert answer.status_code == 204, answer.text
    signed = client.post(
        '/curation/auth/login',
        json={'email': person.email, 'password': 'eight888'},
        headers=here,
    )
    assert signed.status_code == 200, signed.text


def test_a_password_change_checks_the_current_password_and_the_policy_before_it_ends_anything(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    person = world.add_user()
    _login(client, person.email)
    here = _login(client, person.email)
    wrong = client.post(
        '/curation/account/password',
        json={'current_password': 'not the one at all', 'new_password': OTHER_PASSWORD},
        headers=here,
    )
    assert (wrong.status_code, _code(wrong)) == (401, 'login_failed')
    short = client.post(
        '/curation/account/password',
        json={'current_password': PASSWORD, 'new_password': 'x' * 7},
        headers=here,
    )
    assert (short.status_code, _code(short)) == (422, 'password_too_short')
    assert all(row['revoked_at'] is None for row in world.sessions.values())
    assert world.users[person.user_key].password_changed_at is None
    assert world.audit[-1]['outcome'] == 'refused'
    assert 'password' not in str(world.audit[-1]['detail']).replace('current_password_wrong', '')


def test_a_password_change_needs_step_up(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    person = world.add_user()
    headers = _login(client, person.email)
    _stale(world, 1)
    answer = client.post(
        '/curation/account/password',
        json={'current_password': PASSWORD, 'new_password': OTHER_PASSWORD},
        headers=headers,
    )
    assert (answer.status_code, _code(answer)) == (403, 'reauth_required')


def test_the_session_list_marks_this_one_and_serves_a_readable_device(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    person = world.add_user()
    _login(client, person.email, agent='curl/8.5.0')
    here = _login(client, person.email)
    page = client.get('/curation/account/sessions', headers=here).json()
    assert [s['current'] for s in page['sessions']] == [False, True] or [
        s['current'] for s in page['sessions']
    ] == [True, False]
    current = next(s for s in page['sessions'] if s['current'])
    other = next(s for s in page['sessions'] if not s['current'])
    assert (current['device'], current['state'], current['state_label']) == (
        'Firefox on Linux',
        'current',
        'This device',
    )
    assert other['device'] == 'curl'
    assert 'user_agent' not in current
    assert page['next_cursor'] is None


def test_the_session_list_pages_by_cursor_and_refuses_a_foreign_cursor(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    person = world.add_user()
    for _ in range(3):
        headers = _login(client, person.email)
    first = client.get('/curation/account/sessions?limit=2', headers=headers).json()
    assert len(first['sessions']) == 2
    assert first['next_cursor']
    second = client.get(
        f'/curation/account/sessions?limit=2&cursor={first["next_cursor"]}', headers=headers
    ).json()
    assert len(second['sessions']) == 1
    assert second['next_cursor'] is None
    seen = {s['session_id'] for s in first['sessions'] + second['sessions']}
    assert len(seen) == 3
    bad = client.get('/curation/account/sessions?cursor=nonsense', headers=headers)
    assert (bad.status_code, _code(bad)) == (400, 'cursor_invalid')


def test_the_list_holds_only_the_callers_own_live_sessions(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    mine = world.add_user()
    theirs = world.add_user()
    headers = _login(client, mine.email)
    _login(client, theirs.email)
    gone = _login(client, mine.email)
    client.delete(f'/curation/account/sessions/{world.sessions[3]["id"]}', headers=gone)
    page = client.get('/curation/account/sessions', headers=headers).json()
    assert [s['session_id'] for s in page['sessions']] == [str(world.sessions[1]['id'])]


def test_ending_another_session_needs_step_up_and_never_touches_someone_elses(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    mine = world.add_user()
    theirs = world.add_user()
    _login(client, mine.email)
    here = _login(client, mine.email)
    _login(client, theirs.email)
    target = f'/curation/account/sessions/{world.sessions[1]["id"]}'
    _stale(world, 2)
    needs = client.delete(target, headers=here)
    assert (needs.status_code, _code(needs)) == (403, 'reauth_required')
    world.sessions[2]['reauth_at'] = dt.datetime.now(dt.UTC)
    assert client.delete(target, headers=here).status_code == 204
    assert world.sessions[1]['revoked_reason'] == 'revoked'
    assert world.audit[-1]['kind'] == 'session_revoked'
    foreign = client.delete(f'/curation/account/sessions/{world.sessions[3]["id"]}', headers=here)
    assert (foreign.status_code, _code(foreign)) == (404, 'not_found')
    assert world.sessions[3]['revoked_at'] is None
    again = client.delete(target, headers=here)
    assert again.status_code == 404


def test_ending_this_session_signs_out_and_clears_the_cookie_without_step_up(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    person = world.add_user()
    here = _login(client, person.email)
    _stale(world, 1)
    answer = client.delete(f'/curation/account/sessions/{world.sessions[1]["id"]}', headers=here)
    assert answer.status_code == 204
    assert any(c.startswith(f'{SESSION_COOKIE}=;') or 'Max-Age=0' in c for c in set_cookies(answer))
    assert world.sessions[1]['revoked_reason'] == 'sign_out'
    assert world.audit[-1]['kind'] == 'sign_out'


def test_revoke_others_keeps_this_one_and_needs_step_up(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    person = world.add_user()
    _login(client, person.email)
    _login(client, person.email)
    here = _login(client, person.email)
    _stale(world, 3)
    needs = client.post('/curation/account/sessions/revoke_others', headers=here)
    assert (needs.status_code, _code(needs)) == (403, 'reauth_required')
    world.sessions[3]['reauth_at'] = dt.datetime.now(dt.UTC)
    assert client.post('/curation/account/sessions/revoke_others', headers=here).status_code == 204
    assert [world.sessions[k]['revoked_at'] is None for k in (1, 2, 3)] == [False, False, True]
    assert world.audit[-1]['detail'] == {'count': 2}


def test_the_activity_list_holds_only_rows_about_the_person_newest_first_with_names(
    client: TestClient, world: World, extra: AdminWorld
) -> None:
    person = world.add_user(display_name='Ben')
    other = world.add_user(display_name='Cy')
    admin = world.add_user(display_name='Anna', role='admin')
    headers = _login(client, person.email)
    _login(client, other.email)
    world.audit.append(
        {
            'kind': 'setup_link_issued',
            'outcome': 'ok',
            'actor_user_key': admin.user_key,
            'subject_user_key': person.user_key,
            'session_id': None,
            'api_key_id': None,
            'project_id': None,
            'ip': None,
            'user_agent': '',
            'detail': {'superseded': 0},
        }
    )
    page = client.get('/curation/account/activity', headers=headers).json()
    kinds = [e['kind'] for e in page['events']]
    assert kinds == ['setup_link_issued', 'sign_in']
    first = page['events'][0]
    assert first['actor_name'] == 'Anna'
    assert first['summary'] == 'Setup link made by Anna.'
    assert page['events'][1]['summary'] == 'Signed in.'
    assert {e['subject_user_id'] for e in page['events']} == {str(person.id)}
    assert {o['value'] for o in page['kind_options']} >= {'sign_in', 'user_deleted'}


# --- on PostgreSQL (db tier, pending the wave run) -----------------------------------------


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.asyncio
async def test_a_password_change_ends_the_other_sessions_in_the_database(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg
    from _accounts_rows import person
    from limits.storage import storage_from_string

    from src.db.repos import accounts as repo
    from src.services.accounts import account, audit, passwords, rate_limits, sessions
    from src.services.accounts.credentials import credential_tx

    storage = storage_from_string('async+memory://')
    monkeypatch.setattr(rate_limits, '_build_storage', lambda: storage)
    rate_limits._Process.limiter = None
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        key = person(conn)
        conn.execute(
            'UPDATE users SET password_hash = %s WHERE user_key = %s',
            (await passwords.hash_password(PASSWORD), key),
        )
    now = dt.datetime.now(dt.UTC)
    async with credential_tx('seed') as session:
        other = await sessions.issue(
            session, user_key=key, auth_method='password', now=now, ip=None, user_agent=''
        )
        here = await sessions.issue(
            session, user_key=key, auth_method='password', now=now, ip=None, user_agent=''
        )
        record = await repo.session_by_token(session, sessions.token_digest(here.token))
    assert record is not None
    ended = await account.change_password(record, PASSWORD, OTHER_PASSWORD, audit.AuditContext(), 8)
    assert ended == 1
    async with credential_tx('read') as session:
        old = await repo.session_by_token(session, sessions.token_digest(other.token))
        current = await repo.session_by_token(session, sessions.token_digest(here.token))
        user = await repo.user_by_key(session, key)
    assert old is not None
    assert old.revoked_at is not None
    assert current is not None
    assert current.revoked_at is None
    assert user is not None
    ok, _ = await passwords.verify_password(user.password_hash, OTHER_PASSWORD)
    assert ok


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.asyncio
async def test_the_session_list_and_the_activity_list_hold_only_the_persons_own_rows(
    pg: Any,
) -> None:
    import psycopg
    from _accounts_rows import person, session as seed_session

    from src.services.accounts import account, audit
    from src.services.accounts.credentials import credential_tx

    marker = f'act-{uuid.uuid4().hex}'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        mine, theirs = person(conn), person(conn)
        seed_session(conn, mine)
        seed_session(conn, mine)
        seed_session(conn, theirs)
    page = await account.list_sessions(mine, cursor=None, limit=1)
    assert len(page.rows) == 1
    assert page.next_cursor is not None
    rest = await account.list_sessions(mine, cursor=page.next_cursor, limit=1)
    assert len(rest.rows) == 1
    assert rest.next_cursor is None
    assert {r.session_key for r in page.rows + rest.rows}.isdisjoint(
        {r.session_key for r in (await account.list_sessions(theirs, cursor=None, limit=5)).rows}
    )
    for owner in (mine, theirs):
        await audit.record(
            'sign_in',
            'ok',
            audit.AuditContext(user_agent=marker),
            subject_user_key=owner,
            detail={},
        )
    seen = await account.activity(mine, cursor=None, limit=50)
    assert seen.rows
    assert {r.subject_user_id for r in seen.rows} == {seen.rows[0].subject_user_id}
    async with credential_tx('who') as session:
        from src.db.repos import accounts as repo

        me = await repo.user_by_key(session, mine)
    assert me is not None
    assert seen.rows[0].subject_user_id == me.id


def test_the_view_helpers_of_the_auth_router_are_public_and_shared() -> None:
    """``iso`` and ``user_self`` are imported by the account and admin views; no router keeps a copy."""
    from src.routers.curation import _account_views, account, account_api_keys, auth

    assert auth.iso(None) is None
    assert auth.iso(dt.datetime(2026, 12, 1, 10, 0, tzinfo=dt.UTC)) == '2026-12-01T10:00:00Z'
    assert callable(auth.user_self)
    assert account_api_keys.iso is auth.iso
    assert account.user_self is auth.user_self
    assert _account_views.iso is auth.iso
