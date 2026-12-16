"""Sign-in reads the server settings (plan 25 card E7): password sign-in on or off, the shortest password, the
provider offer, a change seen by the next request, and an unreadable stored document refusing sign-in.

The settings row is the world's ``server_settings`` document (``tests/auth/_world.py``); that the store reads the
database and its counter is ``tests/server_settings/test_store.py`` and the plan test of the repository."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest
from _client import HEADERS, cookie_header, set_cookies
from _world import NOW, PASSWORD, World

from src.services.accounts import audit, setup_links


if TYPE_CHECKING:
    from fastapi.testclient import TestClient
    from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = pytest.mark.real_auth
LOGIN = '/curation/auth/login'
STATUS = '/curation/auth/status'


def _login(client: TestClient, email: str | None) -> Any:
    return client.post(LOGIN, json={'email': email, 'password': PASSWORD}, headers=HEADERS)


def _methods(client: TestClient) -> dict[str, dict[str, Any]]:
    answer = client.get(STATUS, headers=HEADERS)
    assert answer.status_code == 200, answer.text
    return {m['method']: m for m in answer.json()['methods']}


def test_password_sign_in_turned_off_in_the_settings_refuses_the_password(
    client: TestClient, world: World
) -> None:
    person = world.add_user()
    assert _login(client, person.email).status_code == 200
    world.sign_in_is(password_sign_in=False)
    refused = _login(client, person.email)
    assert (refused.status_code, refused.json()['detail']['error']) == (401, 'login_failed')
    assert _methods(client)['password']['offered'] is False


def test_a_change_of_the_settings_is_seen_by_the_next_request_and_back(
    client: TestClient, world: World
) -> None:
    person = world.add_user()
    world.sign_in_is(password_sign_in=False)
    assert _login(client, person.email).status_code == 401
    world.sign_in_is(password_sign_in=True)
    assert _login(client, person.email).status_code == 200


def test_the_provider_is_offered_only_while_the_issuer_and_the_client_id_are_both_set(
    client: TestClient, world: World
) -> None:
    assert _methods(client)['oidc']['offered'] is False
    world.sign_in_is(oidc_issuer='https://idp.example.test')
    assert _methods(client)['oidc']['offered'] is False
    world.sign_in_is(oidc_client_id='op-client', oidc_button_text='Sign in with the house')
    offer = _methods(client)['oidc']
    assert offer['offered'] is True
    assert offer['button_text'] == 'Sign in with the house'


def test_the_sign_in_page_is_told_the_shortest_password_of_the_settings(
    client: TestClient, world: World
) -> None:
    assert client.get(STATUS, headers=HEADERS).json()['password_min_length'] == 8
    world.sign_in_is(password_min_length=15)
    assert client.get(STATUS, headers=HEADERS).json()['password_min_length'] == 15


@pytest.mark.asyncio
async def test_a_setup_link_applies_the_shortest_password_of_the_settings(
    client: TestClient, world: World
) -> None:
    person = world.add_user(state='pending', password_hash=None)
    issued = await setup_links.issue(
        cast('AsyncSession', None),  # the fake repositories ignore the session
        user_key=person.user_key,
        context=audit.AuditContext(),
        now=NOW,
    )
    world.sign_in_is(password_min_length=15)
    route = f'/curation/auth/setup/{issued.token}/password'
    short = client.post(route, json={'password': 'x' * 14}, headers=HEADERS)
    assert (short.status_code, short.json()['detail']['error']) == (422, 'password_too_short')
    assert client.post(route, json={'password': 'x' * 15}, headers=HEADERS).status_code == 200


def test_an_unreadable_settings_document_refuses_sign_in_and_never_falls_back_to_the_defaults(
    client: TestClient, world: World
) -> None:
    person = world.add_user()
    world.settings_unreadable = True
    for refused in (_login(client, person.email), client.get(STATUS, headers=HEADERS)):
        assert (refused.status_code, refused.json()['detail']['error']) == (
            503,
            'server_settings_unreadable',
        )
    assert world.sessions == {}


def test_a_broken_section_that_is_not_sign_in_never_stops_sign_in_or_hides_the_passkey(
    client: TestClient, world: World
) -> None:
    """Review finding 1: ``email.port`` out of range, say after a later release tightens a bound."""
    person = world.add_user()
    world.server_settings = {'email': {'port': 9_999_999}}
    assert _login(client, person.email).status_code == 200
    methods = _methods(client)
    assert methods['password']['offered'] is True
    assert 'passkey' in methods


def test_sign_out_still_works_while_the_settings_cannot_be_read(
    client: TestClient, world: World
) -> None:
    person = world.add_user()
    signed_in = _login(client, person.email)
    assert signed_in.status_code == 200
    token = set_cookies(signed_in)[0].split(';')[0].split('=', 1)[1]
    world.settings_unreadable = True
    done = client.post('/curation/auth/logout', headers={**HEADERS, **cookie_header(token)})
    assert done.status_code == 200
    assert done.json()['end_session_url'] is None
