"""The admin acts on a person: the service acts (create, role, quota, state) and the ``/admin/users`` routes."""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import pytest
from _admin_fakes import NOW, AdminWorld, install_admin
from _client import HEADERS, cookie_header, set_cookies
from _world import PASSWORD, World

from src.services.accounts import AccountRefusalError, admin, audit


if TYPE_CHECKING:
    from fastapi.testclient import TestClient
    from sqlalchemy.ext.asyncio import AsyncSession

SESSION = cast('AsyncSession', None)  # the fake repositories ignore the session
CONTEXT = audit.AuditContext(actor_user_key=1)


@pytest.fixture
def extra(monkeypatch: pytest.MonkeyPatch) -> AdminWorld:
    return install_admin(World(), monkeypatch)


def _detail(extra: AdminWorld) -> dict[str, object]:
    return extra.base.audit[-1]['detail']


@pytest.mark.asyncio
async def test_create_person_makes_a_pending_member_and_writes_user_created(
    extra: AdminWorld,
) -> None:
    created = await admin.create_person(
        SESSION,
        email='Ben@Example.test',
        display_name='Ben',
        created_by_user_key=1,
        quota_bytes=5,
        context=CONTEXT,
        now=NOW,
    )
    assert (created.role, created.state, created.email) == ('user', 'pending', 'Ben@Example.test')
    assert extra.quotas[created.user_key] == 5
    assert extra.created_by[created.user_key] == 1
    assert extra.base.kinds() == ['user_created']
    assert extra.base.audit[-1]['subject_user_key'] == created.user_key
    assert _detail(extra) == {'role': 'user', 'state': 'pending'}


@pytest.mark.asyncio
async def test_create_person_refuses_an_email_that_is_taken_whatever_its_case(
    extra: AdminWorld,
) -> None:
    extra.base.add_user(email='ben@example.test')
    with pytest.raises(AccountRefusalError) as refused:
        await admin.create_person(
            SESSION, email='BEN@example.test', display_name='Other', context=CONTEXT, now=NOW
        )
    assert (refused.value.status, refused.value.code) == (409, 'email_taken')
    assert extra.base.kinds() == []


@pytest.mark.asyncio
async def test_create_person_links_a_provider_subject_in_one_insert(extra: AdminWorld) -> None:
    created = await admin.create_person(
        SESSION,
        email='dex@example.test',
        display_name='Dex',
        state='active',
        oidc_issuer='https://idp.example.test',
        oidc_subject='abc',
        context=audit.AuditContext(),
        now=NOW,
    )
    assert created.state == 'active'
    assert extra.oidc[created.user_key] == ('https://idp.example.test', 'abc')


@pytest.mark.asyncio
async def test_create_person_refuses_values_outside_the_closed_lists(extra: AdminWorld) -> None:
    for bad in ({'role': 'root'}, {'state': 'deleted'}, {'quota_bytes': -1}):
        with pytest.raises(ValueError, match='not '):
            await admin.create_person(
                SESSION, email='x@example.test', display_name='X', context=CONTEXT, now=NOW, **bad
            )
    assert extra.base.users == {}


@pytest.mark.asyncio
async def test_set_role_changes_it_and_names_the_field_in_user_changed(extra: AdminWorld) -> None:
    person = extra.base.add_user()
    changed = await admin.set_role(SESSION, person.user_key, 'admin', context=CONTEXT, now=NOW)
    assert changed.role == 'admin'
    assert extra.base.kinds() == ['user_changed']
    assert _detail(extra) == {'field': 'role', 'from': 'user', 'to': 'admin'}


@pytest.mark.asyncio
async def test_set_role_to_the_same_role_writes_nothing(extra: AdminWorld) -> None:
    person = extra.base.add_user()
    await admin.set_role(SESSION, person.user_key, 'user', context=CONTEXT, now=NOW)
    assert extra.base.audit == []


@pytest.mark.asyncio
async def test_the_owners_role_is_protected(extra: AdminWorld) -> None:
    owner = extra.base.add_user(is_owner=True, role='admin')
    with pytest.raises(AccountRefusalError) as refused:
        await admin.set_role(SESSION, owner.user_key, 'user', context=CONTEXT, now=NOW)
    assert (refused.value.status, refused.value.code) == (409, 'owner_protected')
    assert extra.base.users[owner.user_key].role == 'admin'
    assert extra.base.audit == []


@pytest.mark.asyncio
async def test_set_quota_sets_and_clears_it_and_the_owner_may_have_one(extra: AdminWorld) -> None:
    owner = extra.base.add_user(is_owner=True, role='admin')
    await admin.set_quota(SESSION, owner.user_key, 1000, context=CONTEXT, now=NOW)
    assert extra.quotas[owner.user_key] == 1000
    assert _detail(extra) == {'field': 'quota_bytes', 'to': 1000}
    await admin.set_quota(SESSION, owner.user_key, None, context=CONTEXT, now=NOW)
    assert extra.quotas[owner.user_key] is None
    assert _detail(extra) == {'field': 'quota_bytes', 'to': None}
    with pytest.raises(ValueError, match='not '):
        await admin.set_quota(SESSION, owner.user_key, -5, context=CONTEXT, now=NOW)


@pytest.mark.asyncio
async def test_disabling_ends_sessions_and_keys_and_writes_user_disabled(
    extra: AdminWorld,
) -> None:
    person = extra.base.add_user()
    live = extra.base.sessions[1] = {
        'session_key': 1,
        'user_key': person.user_key,
        'revoked_at': None,
    }
    changed = await admin.set_state(SESSION, person.user_key, 'disabled', context=CONTEXT, now=NOW)
    assert changed.state == 'disabled'
    assert live['revoked_at'] == NOW
    assert live['revoked_reason'] == 'user_disabled'
    assert extra.keys_revoked == [person.user_key]
    assert extra.disabled_at[person.user_key] == NOW
    assert extra.base.kinds() == ['user_disabled']
    assert _detail(extra) == {'sessions_revoked': 1, 'keys_revoked': 2}


@pytest.mark.asyncio
async def test_enabling_restores_active_or_pending_by_whether_they_ever_set_up(
    extra: AdminWorld,
) -> None:
    set_up = extra.base.add_user(state='disabled')
    never = extra.base.add_user(state='disabled', password_hash=None)
    for person in (set_up, never):
        await admin.set_state(SESSION, person.user_key, 'active', context=CONTEXT, now=NOW)
    assert extra.base.users[set_up.user_key].state == 'active'
    assert extra.base.users[never.user_key].state == 'pending'
    assert extra.disabled_at[set_up.user_key] is None
    assert extra.base.kinds() == ['user_enabled', 'user_enabled']


@pytest.mark.asyncio
async def test_the_owners_state_is_protected(extra: AdminWorld) -> None:
    owner = extra.base.add_user(is_owner=True, role='admin')
    with pytest.raises(AccountRefusalError) as refused:
        await admin.set_state(SESSION, owner.user_key, 'disabled', context=CONTEXT, now=NOW)
    assert refused.value.code == 'owner_protected'
    assert extra.base.users[owner.user_key].state == 'active'
    assert extra.keys_revoked == []


@pytest.mark.asyncio
async def test_a_person_being_deleted_cannot_be_changed_and_only_active_or_disabled_can_be_set(
    extra: AdminWorld,
) -> None:
    going = extra.base.add_user(state='deleting')
    gone = extra.base.add_user(state='deleted', email=None, password_hash=None)
    for person in (going, gone):
        with pytest.raises(AccountRefusalError) as refused:
            await admin.set_state(SESSION, person.user_key, 'active', context=CONTEXT, now=NOW)
        assert refused.value.code == 'user_not_active'
        with pytest.raises(AccountRefusalError):
            await admin.set_role(SESSION, person.user_key, 'admin', context=CONTEXT, now=NOW)
    active = extra.base.add_user()
    with pytest.raises(ValueError, match='not '):
        await admin.set_state(SESSION, active.user_key, 'deleting', context=CONTEXT, now=NOW)


@pytest.mark.asyncio
async def test_an_unknown_person_is_not_found(extra: AdminWorld) -> None:
    with pytest.raises(admin.PersonNotFoundError):
        await admin.set_role(SESSION, 99, 'admin', context=CONTEXT, now=NOW)


@pytest.mark.asyncio
async def test_a_person_who_has_not_set_up_cannot_be_made_active_by_hand(extra: AdminWorld) -> None:
    waiting = extra.base.add_user(state='pending', password_hash=None)
    with pytest.raises(AccountRefusalError) as refused:
        await admin.set_state(SESSION, waiting.user_key, 'active', context=CONTEXT, now=NOW)
    assert refused.value.code == 'user_not_active'
    assert extra.base.audit == []


# --- the routes ----------------------------------------------------------------------------


@pytest.fixture
def rworld(world: World, monkeypatch: pytest.MonkeyPatch) -> AdminWorld:
    return install_admin(world, monkeypatch)


def _sign_in(client: TestClient, email: str | None) -> dict[str, str]:
    answer = client.post(
        '/curation/auth/login', json={'email': email, 'password': PASSWORD}, headers=HEADERS
    )
    assert answer.status_code == 200, answer.text
    return {**HEADERS, **cookie_header(set_cookies(answer)[0].split(';')[0].split('=', 1)[1])}


def _admin(client: TestClient, world: World, **changes: Any) -> dict[str, str]:
    person = world.add_user(role='admin', **changes)
    return _sign_in(client, person.email)


def _stale(world: World) -> None:
    for row in world.sessions.values():
        row['reauth_at'] = dt.datetime.now(dt.UTC) - dt.timedelta(hours=1)


def _error(answer: Any) -> str:
    return str(answer.json()['detail']['error'])


@pytest.mark.real_auth
def test_every_admin_route_refuses_a_member_and_a_stranger(
    client: TestClient, world: World, rworld: AdminWorld
) -> None:
    member = world.add_user()
    headers = _sign_in(client, member.email)
    some = str(member.id)
    calls = [
        ('get', '/curation/admin/users', None),
        ('post', '/curation/admin/users', {}),
        ('get', f'/curation/admin/users/{some}', None),
        ('patch', f'/curation/admin/users/{some}', {'role': 'admin'}),
        ('post', f'/curation/admin/users/{some}/setup_link', None),
        ('get', f'/curation/admin/users/{some}/sessions', None),
        ('post', f'/curation/admin/users/{some}/sessions/revoke', None),
        ('get', '/curation/admin/audit', None),
    ]
    for method, path, body in calls:
        kwargs: dict[str, Any] = {} if body is None else {'json': body}
        assert getattr(client, method)(path, headers=headers, **kwargs).status_code == 403, path
        assert getattr(client, method)(path, headers=HEADERS, **kwargs).status_code == 401, path
    assert world.users[member.user_key].role == 'user'


@pytest.mark.real_auth
def test_the_list_pages_newest_first_filters_and_hides_tombstones(
    client: TestClient, world: World, rworld: AdminWorld
) -> None:
    headers = _admin(client, world)
    now = dt.datetime.now(dt.UTC)
    for n in range(4):
        world.add_user(display_name=f'Member {n}', created_at=now - dt.timedelta(hours=n + 1))
    world.add_user(display_name='Gone', state='deleted', email=None, password_hash=None)
    world.add_user(display_name='Off', state='disabled')
    first = client.get('/curation/admin/users?limit=3', headers=headers).json()
    assert len(first['users']) == 3
    assert first['next_cursor']
    assert 'Gone' not in {u['display_name'] for u in first['users']}
    second = client.get(
        f'/curation/admin/users?limit=3&cursor={first["next_cursor"]}', headers=headers
    ).json()
    names = [u['display_name'] for u in first['users'] + second['users']]
    assert 'Gone' not in names
    assert len(names) == len(set(names)) == 6
    assert [o['value'] for o in first['role_options']] == ['admin', 'user']
    assert [o['value'] for o in first['state_options']] == ['active', 'disabled']
    only = client.get('/curation/admin/users?state=disabled', headers=headers).json()
    assert [u['display_name'] for u in only['users']] == ['Off']
    gone = client.get('/curation/admin/users?state=deleted', headers=headers).json()
    assert [u['display_name'] for u in gone['users']] == ['Gone']
    found = client.get('/curation/admin/users?q=member%203', headers=headers).json()
    assert [u['display_name'] for u in found['users']] == ['Member 3']
    bad = client.get('/curation/admin/users?cursor=nonsense', headers=headers)
    assert (bad.status_code, _error(bad)) == (400, 'cursor_invalid')


@pytest.mark.real_auth
def test_a_person_shows_what_they_own_and_the_owner_is_marked_protected(
    client: TestClient, world: World, rworld: AdminWorld
) -> None:
    headers = _admin(client, world)
    owner = world.add_user(is_owner=True, role='admin', display_name='Owner')
    ben = world.add_user(display_name='Ben')
    one, two = uuid.uuid4(), uuid.uuid4()
    rworld.owned[ben.user_key] = [one, two]
    rworld.bytes_of[one] = 700
    rworld.bytes_of[two] = 300
    rworld.photos_of[one] = 12
    rworld.photos_of[two] = 30
    rworld.roots[ben.user_key] = ['family']
    rworld.quotas[ben.user_key] = 5000
    world.passkeys[ben.user_key] = 2
    shown = client.get(f'/curation/admin/users/{ben.id}', headers=headers).json()
    assert (shown['used_bytes'], shown['library_count'], shown['photo_count']) == (1000, 2, 42)
    assert (shown['passkey_count'], shown['source_roots'], shown['quota_bytes']) == (
        2,
        ['family'],
        5000,
    )
    assert shown['has_password'] is True
    assert shown['owner_protected'] is False
    assert shown['setup_link_allowed'] is True
    protected = client.get(f'/curation/admin/users/{owner.id}', headers=headers).json()
    assert (protected['owner_protected'], protected['setup_link_allowed']) == (True, False)
    assert 'password' not in str(protected).replace('has_password', '')
    unknown = client.get(f'/curation/admin/users/{uuid.uuid4()}', headers=headers)
    assert (unknown.status_code, _error(unknown)) == (404, 'not_found')


@pytest.mark.real_auth
def test_creating_a_person_answers_the_setup_link_once_and_the_link_works(
    client: TestClient, world: World, rworld: AdminWorld
) -> None:
    headers = _admin(client, world)
    answer = client.post(
        '/curation/admin/users',
        json={'email': 'ben@example.test', 'display_name': 'Ben', 'quota_bytes': 9},
        headers={**headers, 'origin': 'http://localhost:5184'},
    )
    assert answer.status_code == 201, answer.text
    body = answer.json()
    assert body['user']['state'] == 'pending'
    assert body['user']['quota_bytes'] == 9
    assert body['setup_link'].startswith('http://localhost:5184/setup/')
    assert body['warning']
    assert world.kinds()[-2:] == ['user_created', 'setup_link_issued']
    assert all('setup/' not in str(row['detail']) for row in world.audit)
    token = body['setup_link'].rsplit('/', 1)[1]
    assert client.get(f'/curation/auth/setup/{token}').status_code == 200
    shown = client.get(f'/curation/admin/users/{body["user"]["user_id"]}', headers=headers)
    assert 'setup_link' not in shown.json()


@pytest.mark.real_auth
def test_creating_a_person_needs_step_up_and_refuses_an_email_that_is_taken(
    client: TestClient, world: World, rworld: AdminWorld
) -> None:
    headers = _admin(client, world)
    world.add_user(email='taken@example.test')
    body = {'email': 'Taken@Example.test', 'display_name': 'Other'}
    taken = client.post('/curation/admin/users', json=body, headers=headers)
    assert (taken.status_code, _error(taken)) == (409, 'email_taken')
    bad = client.post(
        '/curation/admin/users', json={'email': 'nope', 'display_name': 'X'}, headers=headers
    )
    assert bad.status_code == 422
    _stale(world)
    fresh_body = {'email': 'new@example.test', 'display_name': 'New'}
    needs = client.post('/curation/admin/users', json=fresh_body, headers=headers)
    assert (needs.status_code, _error(needs)) == (403, 'reauth_required')
    assert not any(u.email == 'new@example.test' for u in world.users.values())


@pytest.mark.real_auth
def test_a_patch_changes_role_name_and_quota_and_each_writes_its_row(
    client: TestClient, world: World, rworld: AdminWorld
) -> None:
    headers = _admin(client, world)
    ben = world.add_user(display_name='Ben')
    answer = client.patch(
        f'/curation/admin/users/{ben.id}',
        json={'role': 'admin', 'display_name': 'Benjamin', 'quota_bytes': 77},
        headers=headers,
    )
    assert answer.status_code == 200, answer.text
    assert (answer.json()['role'], answer.json()['display_name']) == ('admin', 'Benjamin')
    assert answer.json()['quota_bytes'] == 77
    rows = [r['detail'] for r in world.audit if r['kind'] == 'user_changed']
    assert {r['field'] for r in rows} == {'role', 'display_name', 'quota_bytes'}
    cleared = client.patch(
        f'/curation/admin/users/{ben.id}', json={'quota_bytes': None}, headers=headers
    )
    assert cleared.json()['quota_bytes'] is None
    empty = client.patch(f'/curation/admin/users/{ben.id}', json={}, headers=headers)
    assert empty.status_code == 422


@pytest.mark.real_auth
def test_a_patch_needs_step_up_and_an_unknown_person_is_404(
    client: TestClient, world: World, rworld: AdminWorld
) -> None:
    headers = _admin(client, world)
    ben = world.add_user()
    missing = client.patch(
        f'/curation/admin/users/{uuid.uuid4()}', json={'role': 'admin'}, headers=headers
    )
    assert (missing.status_code, _error(missing)) == (404, 'not_found')
    _stale(world)
    needs = client.patch(f'/curation/admin/users/{ben.id}', json={'role': 'admin'}, headers=headers)
    assert (needs.status_code, _error(needs)) == (403, 'reauth_required')
    assert world.users[ben.user_key].role == 'user'


@pytest.mark.real_auth
def test_the_owner_is_protected_from_role_state_link_and_session_acts_by_every_administrator(
    client: TestClient, world: World, rworld: AdminWorld
) -> None:
    owner = world.add_user(is_owner=True, role='admin', display_name='Owner')
    own_headers = _sign_in(client, owner.email)
    other_headers = _admin(client, world)
    for headers in (other_headers, own_headers):
        for body in ({'role': 'user'}, {'state': 'disabled'}):
            denied = client.patch(f'/curation/admin/users/{owner.id}', json=body, headers=headers)
            assert (denied.status_code, _error(denied)) == (409, 'owner_protected')
        link = client.post(f'/curation/admin/users/{owner.id}/setup_link', headers=headers)
        assert (link.status_code, _error(link)) == (409, 'owner_protected')
        ended = client.post(f'/curation/admin/users/{owner.id}/sessions/revoke', headers=headers)
        assert (ended.status_code, _error(ended)) == (409, 'owner_protected')
    assert (world.users[owner.user_key].role, world.users[owner.user_key].state) == (
        'admin',
        'active',
    )
    assert all(
        r['revoked_at'] is None for r in world.sessions.values() if r['user_key'] == owner.user_key
    )
    assert world.flows == []
    ok = client.patch(
        f'/curation/admin/users/{owner.id}', json={'quota_bytes': 100}, headers=other_headers
    )
    assert ok.status_code == 200


@pytest.mark.real_auth
def test_disabling_a_person_ends_their_session_at_once_and_enabling_lets_them_back(
    client: TestClient, world: World, rworld: AdminWorld
) -> None:
    headers = _admin(client, world)
    ben = world.add_user()
    ben_headers = _sign_in(client, ben.email)
    assert client.get('/curation/account', headers=ben_headers).status_code == 200
    off = client.patch(
        f'/curation/admin/users/{ben.id}', json={'state': 'disabled'}, headers=headers
    )
    assert off.json()['state'] == 'disabled'
    assert off.json()['disabled_at'] is not None
    gone = client.get('/curation/account', headers=ben_headers)
    assert (gone.status_code, _error(gone)) == (401, 'session_expired')
    assert rworld.keys_revoked == [ben.user_key]
    assert any(r.get('revoked_reason') == 'user_disabled' for r in world.sessions.values())
    refused = client.post(
        '/curation/auth/login', json={'email': ben.email, 'password': PASSWORD}, headers=HEADERS
    )
    assert refused.status_code == 401
    on = client.patch(f'/curation/admin/users/{ben.id}', json={'state': 'active'}, headers=headers)
    assert on.json()['state'] == 'active'
    assert on.json()['disabled_at'] is None
    assert (
        client.post(
            '/curation/auth/login', json={'email': ben.email, 'password': PASSWORD}, headers=HEADERS
        ).status_code
        == 200
    )
    assert 'user_disabled' in world.kinds()
    assert 'user_enabled' in world.kinds()


@pytest.mark.real_auth
def test_require_passkey_is_refused_for_a_person_with_no_passkey_and_audited_when_set(
    client: TestClient, world: World, rworld: AdminWorld
) -> None:
    headers = _admin(client, world)
    ben = world.add_user()
    refused = client.patch(
        f'/curation/admin/users/{ben.id}', json={'require_passkey': True}, headers=headers
    )
    assert (refused.status_code, _error(refused)) == (409, 'passkey_required')
    assert world.users[ben.user_key].require_passkey is False
    world.passkeys[ben.user_key] = 1
    done = client.patch(
        f'/curation/admin/users/{ben.id}', json={'require_passkey': True}, headers=headers
    )
    assert done.json()['require_passkey'] is True
    assert world.audit[-1]['detail'] == {'field': 'require_passkey', 'to': True}


@pytest.mark.real_auth
def test_a_new_setup_link_replaces_the_old_one_and_is_audited_for_another_administrator_too(
    client: TestClient, world: World, rworld: AdminWorld
) -> None:
    headers = _admin(client, world)
    colleague = world.add_user(role='admin', state='pending', password_hash=None)
    first = client.post(f'/curation/admin/users/{colleague.id}/setup_link', headers=headers)
    second = client.post(f'/curation/admin/users/{colleague.id}/setup_link', headers=headers)
    assert first.status_code == second.status_code == 200
    assert first.json()['setup_link'] != second.json()['setup_link']
    first_token = first.json()['setup_link'].rsplit('/', 1)[1]
    assert client.get(f'/curation/auth/setup/{first_token}').status_code == 404
    assert world.kinds().count('setup_link_issued') == 2
    assert world.audit[-1]['subject_user_key'] == colleague.user_key
    off = world.add_user(state='disabled')
    denied = client.post(f'/curation/admin/users/{off.id}/setup_link', headers=headers)
    assert (denied.status_code, _error(denied)) == (403, 'user_not_active')
    _stale(world)
    needs = client.post(f'/curation/admin/users/{colleague.id}/setup_link', headers=headers)
    assert (needs.status_code, _error(needs)) == (403, 'reauth_required')


@pytest.mark.real_auth
def test_an_administrator_lists_and_ends_a_persons_sessions(
    client: TestClient, world: World, rworld: AdminWorld
) -> None:
    headers = _admin(client, world)
    ben = world.add_user()
    ben_headers = _sign_in(client, ben.email)
    _sign_in(client, ben.email)
    page = client.get(f'/curation/admin/users/{ben.id}/sessions', headers=headers).json()
    assert len(page['sessions']) == 2
    assert not any(s['current'] for s in page['sessions'])
    ended = client.post(f'/curation/admin/users/{ben.id}/sessions/revoke', headers=headers)
    assert ended.status_code == 204
    assert client.get('/curation/account', headers=ben_headers).status_code == 401
    assert world.kinds()[-1] == 'session_revoked'
    assert world.audit[-1]['detail'] == {'count': 2}
    assert (
        client.get(f'/curation/admin/users/{ben.id}/sessions', headers=headers).json()['sessions']
        == []
    )
    missing = client.get(f'/curation/admin/users/{uuid.uuid4()}/sessions', headers=headers)
    assert missing.status_code == 404


@pytest.mark.real_auth
def test_the_first_page_of_the_audit_log_serves_the_total_and_later_pages_do_not(
    client: TestClient, world: World, rworld: AdminWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    headers = _admin(client, world, display_name='Anna')
    ben = world.add_user(display_name='Ben')
    client.patch(f'/curation/admin/users/{ben.id}', json={'role': 'admin'}, headers=headers)
    first = client.get('/curation/admin/audit?limit=1', headers=headers).json()
    everything = client.get('/curation/admin/audit?limit=200', headers=headers).json()
    assert first['total'] == len(everything['events'])
    assert first['total_capped'] is False
    later = client.get(
        f'/curation/admin/audit?limit=1&cursor={first["next_cursor"]}', headers=headers
    ).json()
    assert later['total'] is None
    monkeypatch.setattr(admin, 'AUDIT_COUNT_CAP', 1)
    capped = client.get('/curation/admin/audit?limit=1', headers=headers).json()
    assert (capped['total'], capped['total_capped']) == (1, True)


@pytest.mark.real_auth
def test_the_audit_log_filters_by_kind_person_and_time_and_names_people_as_they_are_now(
    client: TestClient, world: World, rworld: AdminWorld
) -> None:
    headers = _admin(client, world, display_name='Anna')
    ben = world.add_user(display_name='Ben')
    cy = world.add_user(display_name='Cy')
    client.patch(f'/curation/admin/users/{ben.id}', json={'role': 'admin'}, headers=headers)
    client.patch(f'/curation/admin/users/{cy.id}', json={'quota_bytes': 5}, headers=headers)
    everything = client.get('/curation/admin/audit?limit=200', headers=headers).json()
    assert [e['kind'] for e in everything['events']].count('user_changed') == 2
    kind = client.get('/curation/admin/audit?kind=user_changed', headers=headers).json()
    assert {e['kind'] for e in kind['events']} == {'user_changed'}
    about = client.get(f'/curation/admin/audit?user_id={ben.id}', headers=headers).json()
    assert {e['subject_user_id'] for e in about['events']} == {str(ben.id)}
    assert about['events'][0]['summary'] == 'Person changed: Ben, by Anna.'
    world.users[ben.user_key] = replace(world.users[ben.user_key], display_name='Benjamin')
    renamed = client.get(f'/curation/admin/audit?user_id={ben.id}', headers=headers).json()
    assert renamed['events'][0]['subject_name'] == 'Benjamin'
    assert 'Ben' not in str(world.audit[-1]['detail'])
    future = '2999-01-01T00:00:00Z'
    assert (
        client.get(f'/curation/admin/audit?from={future}', headers=headers).json()['events'] == []
    )
    past = '2000-01-01T00:00:00Z'
    assert (
        len(client.get(f'/curation/admin/audit?from={past}', headers=headers).json()['events']) > 0
    )
    assert client.get(f'/curation/admin/audit?to={past}', headers=headers).json()['events'] == []
    assert client.get('/curation/admin/audit?from=yesterday', headers=headers).status_code == 422
    assert (
        client.get(f'/curation/admin/audit?user_id={uuid.uuid4()}', headers=headers).status_code
        == 404
    )
    paged = client.get('/curation/admin/audit?limit=1', headers=headers).json()
    assert len(paged['events']) == 1
    assert paged['next_cursor']


# --- on PostgreSQL (db tier, pending the wave run) -----------------------------------------


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.asyncio
async def test_the_people_page_keysets_filters_and_escapes_the_search(pg: Any) -> None:
    import psycopg
    from _accounts_rows import person

    from src.db.repos import accounts as repo
    from src.services.accounts.credentials import credential_tx

    marker = uuid.uuid4().hex[:8]
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for n in range(5):
            key = person(conn, email=f'{marker}-{n}@example.test')
            conn.execute(
                "UPDATE users SET display_name = %s, created_at = now() - %s * interval '1 minute' "
                'WHERE user_key = %s',
                (f'{marker} person {n}', n, key),
            )
        gone = person(conn, email=None, state='deleted')
        conn.execute(
            'UPDATE users SET display_name = %s WHERE user_key = %s', (f'{marker} gone', gone)
        )
    async with credential_tx('test people') as session:
        first = await repo.people_page(session, state=None, q=marker, after=None, limit=2)
        assert [r.display_name for r in first] == [f'{marker} person {n}' for n in range(3)]
        last = first[1]
        second = await repo.people_page(
            session, state=None, q=marker, after=(last.created_at, last.user_key), limit=2
        )
        assert [r.display_name for r in second] == [f'{marker} person {n}' for n in (2, 3, 4)]
        deleted = await repo.people_page(session, state='deleted', q=marker, after=None, limit=5)
        assert [r.display_name for r in deleted] == [f'{marker} gone']
        wildcard = await repo.people_page(session, state=None, q='%', after=None, limit=5)
        assert wildcard == []


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.asyncio
async def test_a_disabled_persons_session_and_key_are_refused_at_once(pg: Any) -> None:
    import hashlib

    import psycopg
    from _accounts_rows import person

    from src.db.repos import accounts as repo
    from src.domain.api_key_secrets import secret_digest
    from src.services.accounts import sessions
    from src.services.accounts.credentials import credential_tx

    secret = uuid.uuid4().hex * 2
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        key = person(conn)
        conn.execute(
            'INSERT INTO api_keys (kind, user_key, name, prefix, secret_sha256, scopes) '
            "VALUES ('person', %s, 'k', 'abcd1234', %s, ARRAY['library.read'])",
            (key, secret_digest(secret)),
        )
    async with credential_tx('seed session') as session:
        issued = await sessions.issue(
            session,
            user_key=key,
            auth_method='password',
            now=dt.datetime.now(dt.UTC),
            ip=None,
            user_agent='',
        )
    async with credential_tx('disable') as session:
        await admin.set_state(
            session, key, 'disabled', context=audit.AuditContext(actor_user_key=key)
        )
    async with credential_tx('read') as session:
        record = await repo.session_by_token(session, sessions.token_digest(issued.token))
        found = await repo.key_by_secret(session, secret_digest(secret))
    assert record is not None
    assert (record.state, record.revoked_at is not None) == ('disabled', True)
    assert found is not None
    assert found.revoked_at is not None
    assert hashlib.sha256(secret.encode()).digest() == secret_digest(secret)


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.asyncio
async def test_each_audit_kind_of_this_lane_is_written_once_and_a_taken_email_is_refused(
    pg: Any,
) -> None:
    import psycopg
    from _accounts_rows import person
    from sqlalchemy import text

    from src.services.accounts.credentials import credential_tx

    marker = f'adm-{uuid.uuid4().hex}'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        actor = person(conn, role='admin')
    context = audit.AuditContext(actor_user_key=actor, user_agent=marker)
    kinds = (
        'user_created',
        'user_changed',
        'user_disabled',
        'user_enabled',
        'user_delete_scheduled',
        'user_delete_cancelled',
        'user_deleted',
        'session_revoked',
        'setup_link_issued',
        'password_changed',
    )
    for kind in kinds:
        await audit.record(kind, 'ok', context, subject_user_key=actor, detail={})
    async with credential_tx('read audit') as session:
        rows = (
            (
                await session.execute(
                    text('SELECT kind FROM audit_events WHERE user_agent = :ua ORDER BY event_key'),
                    {'ua': marker},
                )
            )
            .scalars()
            .all()
        )
        assert list(rows) == list(kinds)
        email = f'{marker}@example.test'
        await admin.create_person(
            session, email=email, display_name='A', context=context, now=dt.datetime.now(dt.UTC)
        )
    with pytest.raises(AccountRefusalError) as refused:
        async with credential_tx('again') as session:
            await admin.create_person(
                session,
                email=email.upper(),
                display_name='B',
                context=context,
                now=dt.datetime.now(dt.UTC),
            )
    assert refused.value.code == 'email_taken'


@pytest.mark.real_auth
def test_a_setup_link_sent_by_email_is_queued_and_the_answer_never_holds_it(
    client: TestClient, world: World, rworld: AdminWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.accounts import setup_links

    queued: list[tuple[int, str, dict[str, Any], str]] = []

    async def enqueue(
        _session: Any, user_key: int, kind: str, payload: dict[str, Any], dedupe_key: str
    ) -> bool:
        queued.append((user_key, kind, payload, dedupe_key))
        return True

    monkeypatch.setattr(setup_links, 'enqueue', enqueue)
    monkeypatch.setenv('OP_PUBLIC_URL', 'https://photos.example.test')
    from src.config.accounts import account_settings

    account_settings.cache_clear()
    try:
        headers = _admin(client, world)
        person = world.add_user()
        by_admin = client.post(
            f'/curation/admin/users/{person.id}/setup_link', headers=headers
        ).json()
        assert by_admin['setup_link']
        assert by_admin['queued'] is False
        assert queued == []
        answer = client.post(
            f'/curation/admin/users/{person.id}/setup_link?channel=email', headers=headers
        )
    finally:
        account_settings.cache_clear()
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert (body['setup_link'], body['queued'], body['warning']) == (None, True, None)
    [(user_key, kind, payload, _key)] = queued
    assert (user_key, kind) == (person.user_key, 'account_link')
    assert payload['url'].startswith('https://photos.example.test/setup/')
    token = payload['url'].rsplit('/', 1)[1]
    assert token not in answer.text
    assert client.get(f'/curation/auth/setup/{token}').status_code == 200


@pytest.mark.real_auth
def test_a_setup_link_by_email_with_no_mail_account_is_refused_and_says_to_copy_it(
    client: TestClient, world: World, rworld: AdminWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('OP_SMTP_HOST', raising=False)
    from src.config.smtp import smtp_settings

    smtp_settings.cache_clear()
    headers = _admin(client, world)
    person = world.add_user()
    answer = client.post(
        f'/curation/admin/users/{person.id}/setup_link?channel=email', headers=headers
    )
    assert answer.status_code == 409
    assert answer.json()['detail']['error'] == 'share_public_url_missing'
