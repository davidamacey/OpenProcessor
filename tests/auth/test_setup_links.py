"""Setup links: single use, expiry, supersede, reset and the owner's first setup (INTERFACE section 6, F6)."""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, cast

import pytest
from _client import HEADERS, cookie_header, set_cookies
from _world import NOW, PASSWORD, World

from src.domain.access import SETUP_LINK_TTL
from src.services.accounts import audit, setup_links


if TYPE_CHECKING:
    from fastapi.testclient import TestClient
    from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = pytest.mark.real_auth
CHOSEN = 'my own chosen long phrase'


async def _link(world: World, user_key: int) -> str:
    issued = await setup_links.issue(
        cast('AsyncSession', None),  # the fake repositories ignore the session
        user_key=user_key,
        context=audit.AuditContext(),
        now=NOW,
    )
    return issued.token


def _post(client: TestClient, token: str, **body: object) -> Any:
    return client.post(
        f'/curation/auth/setup/{token}/password', json={'password': CHOSEN, **body}, headers=HEADERS
    )


@pytest.mark.asyncio
async def test_a_link_is_valid_for_72_hours_and_stores_only_a_hash(world: World) -> None:
    person = world.add_user(state='pending', password_hash=None)
    token = await _link(world, person.user_key)
    flow = world.flows[0]
    assert flow['expires_at'] == NOW + SETUP_LINK_TTL
    assert flow['token'] != token.encode()
    assert world.kinds() == ['setup_link_issued']


@pytest.mark.asyncio
async def test_a_new_link_supersedes_the_earlier_unused_ones_and_says_so(world: World) -> None:
    person = world.add_user(state='pending', password_hash=None)
    first = await _link(world, person.user_key)
    await _link(world, person.user_key)
    assert world.flows[0]['used_at'] is not None
    assert world.flows[1]['used_at'] is None
    assert world.audit[-1]['detail'] == {'superseded': 1}
    assert first


@pytest.mark.asyncio
async def test_the_setup_page_names_the_person_and_whether_the_email_may_be_chosen(
    client: TestClient, world: World
) -> None:
    person = world.add_user(state='pending', password_hash=None, email=None, display_name='Ben')
    token = await _link(world, person.user_key)
    answer = client.get(f'/curation/auth/setup/{token}')
    assert answer.status_code == 200
    body = answer.json()
    assert (body['display_name'], body['email'], body['email_editable']) == ('Ben', None, True)
    assert body['require_passkey'] is False


@pytest.mark.asyncio
async def test_an_unknown_used_or_expired_link_is_404_and_the_same_answer(
    client: TestClient, world: World
) -> None:
    person = world.add_user(state='pending', password_hash=None)
    used = await _link(world, person.user_key)
    world.flows[0]['used_at'] = NOW
    expired = await _link(world, person.user_key)
    world.flows[1]['expires_at'] = NOW - dt.timedelta(seconds=1)
    answers = [client.get(f'/curation/auth/setup/{t}') for t in (used, expired, 'nope')]
    assert {a.status_code for a in answers} == {404}
    assert {a.json()['detail']['error'] for a in answers} == {'setup_link_invalid'}


@pytest.mark.asyncio
async def test_a_link_signs_the_person_in_activates_them_and_cannot_be_used_twice(
    client: TestClient, world: World
) -> None:
    person = world.add_user(state='pending', password_hash=None, email=None)
    token = await _link(world, person.user_key)
    first = _post(client, token, display_name='Ben', email='ben@example.test')
    assert first.status_code == 200, first.text
    assert set_cookies(first)
    assert first.json()['auth_method'] == 'setup'
    assert first.json()['user']['has_password'] is True
    stored = world.users[person.user_key]
    assert (stored.state, stored.email, stored.display_name) == (
        'active',
        'ben@example.test',
        'Ben',
    )
    assert stored.password_hash
    assert stored.password_hash.startswith('$argon2id$')
    second = _post(client, token)
    assert (second.status_code, second.json()['detail']['error']) == (404, 'setup_link_invalid')
    kinds = world.kinds()
    assert kinds.count('setup_completed') == 1
    assert world.audit[-1]['detail']['reset'] is False


@pytest.mark.asyncio
async def test_the_owners_first_setup_writes_owner_setup(client: TestClient, world: World) -> None:
    owner = world.add_user(is_owner=True, role='admin', state='pending', password_hash=None)
    token = await _link(world, owner.user_key)
    assert _post(client, token).status_code == 200
    assert world.kinds()[-2:] == ['setup_completed', 'owner_setup']
    assert world.users[owner.user_key].state == 'active'


@pytest.mark.asyncio
async def test_a_refused_password_does_not_spend_the_link(client: TestClient, world: World) -> None:
    person = world.add_user(state='pending', password_hash=None)
    token = await _link(world, person.user_key)
    short = client.post(
        f'/curation/auth/setup/{token}/password', json={'password': 'x' * 7}, headers=HEADERS
    )
    assert (short.status_code, short.json()['detail']['error']) == (422, 'password_too_short')
    assert world.flows[0]['used_at'] is None
    assert _post(client, token).status_code == 200


@pytest.mark.asyncio
async def test_a_link_for_a_person_who_already_signs_in_is_a_reset_that_ends_their_sessions(
    client: TestClient, world: World
) -> None:
    person = world.add_user()
    login = client.post(
        '/curation/auth/login', json={'email': person.email, 'password': PASSWORD}, headers=HEADERS
    )
    old_token = login.headers['set-cookie'].split(';')[0].split('=', 1)[1]
    token = await _link(world, person.user_key)
    assert _post(client, token).status_code == 200
    assert client.get('/curation/auth/session', headers=cookie_header(old_token)).status_code == 401
    assert world.audit[-1]['detail']['reset'] is True
    assert world.audit[-1]['detail']['sessions_revoked'] == 1


@pytest.mark.asyncio
async def test_a_person_who_must_use_a_passkey_is_not_offered_the_password_path(
    client: TestClient, world: World
) -> None:
    person = world.add_user(state='pending', password_hash=None, require_passkey=True)
    token = await _link(world, person.user_key)
    answer = _post(client, token)
    assert (answer.status_code, answer.json()['detail']['error']) == (403, 'passkey_required')
    assert world.flows[0]['used_at'] is None


@pytest.mark.asyncio
async def test_a_person_without_an_email_must_give_one_and_a_refusal_keeps_the_link(
    client: TestClient, world: World
) -> None:
    owner = world.add_user(is_owner=True, state='pending', password_hash=None, email=None)
    token = await _link(world, owner.user_key)
    refused = _post(client, token, display_name='Ann')
    assert (refused.status_code, refused.json()['detail']['error']) == (422, 'email_required')
    assert world.users[owner.user_key].state == 'pending'
    done = _post(client, token, display_name='Ann', email='ann@example.test')
    assert done.status_code == 200, done.text
    assert world.users[owner.user_key].email == 'ann@example.test'


@pytest.mark.asyncio
async def test_an_email_another_person_has_is_409_and_keeps_the_link(
    client: TestClient, world: World
) -> None:
    world.add_user(email='taken@example.test')
    person = world.add_user(state='pending', password_hash=None, email=None)
    token = await _link(world, person.user_key)
    answer = _post(client, token, email='taken@example.test')
    assert (answer.status_code, answer.json()['detail']['error']) == (409, 'email_taken')


@pytest.mark.asyncio
async def test_the_setup_routes_are_counted_per_address(client: TestClient, world: World) -> None:
    last = None
    for _ in range(11):
        last = client.get('/curation/auth/setup/guess')
    assert last is not None
    assert (last.status_code, last.json()['detail']['error']) == (429, 'too_many_attempts')


@pytest.mark.asyncio
async def test_valid_reads_from_one_address_are_never_counted(
    client: TestClient, world: World
) -> None:
    person = world.add_user(state='pending', password_hash=None)
    token = await _link(world, person.user_key)
    answers = [client.get(f'/curation/auth/setup/{token}') for _ in range(11)]
    assert [a.status_code for a in answers] == [200] * 11


@pytest.mark.asyncio
async def test_ten_bad_tokens_from_one_address_refuse_the_eleventh_even_a_valid_one(
    client: TestClient, world: World
) -> None:
    person = world.add_user(state='pending', password_hash=None)
    token = await _link(world, person.user_key)
    for n in range(10):
        assert client.get(f'/curation/auth/setup/guess{n}').status_code == 404
    refused = client.get(f'/curation/auth/setup/{token}')
    assert (refused.status_code, refused.json()['detail']['error']) == (429, 'too_many_attempts')
