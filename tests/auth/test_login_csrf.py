"""A cross-site form must not sign a victim in (login CSRF), nor act with a victim's cookie (finding B7)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from _client import HEADERS, cookie_header, set_cookies
from _world import PASSWORD, World


if TYPE_CHECKING:
    from fastapi.testclient import TestClient

pytestmark = pytest.mark.real_auth
LOGIN = '/curation/auth/login'


def test_a_foreign_origin_post_of_valid_credentials_is_403_and_sets_no_cookie(
    client: TestClient, world: World
) -> None:
    person = world.add_user()
    answer = client.post(
        LOGIN,
        json={'email': person.email, 'password': PASSWORD},
        headers={'origin': 'https://evil.example.test'},
    )
    assert answer.status_code == 403
    assert answer.json()['detail']['error'] == 'csrf_origin_mismatch'
    assert not set_cookies(answer)
    assert not world.sessions


@pytest.mark.parametrize(
    'headers',
    [{'origin': 'null'}, {'sec-fetch-site': 'cross-site'}, {'sec-fetch-site': 'same-site'}, {}],
    ids=['null-origin', 'cross-site', 'same-site', 'no-header'],
)
def test_the_other_cross_site_shapes_are_refused_too(
    client: TestClient, world: World, headers: dict[str, str]
) -> None:
    person = world.add_user()
    answer = client.post(LOGIN, json={'email': person.email, 'password': PASSWORD}, headers=headers)
    assert answer.status_code == 403
    assert not world.sessions


def test_the_servers_own_origin_and_a_same_origin_fetch_are_let_through(
    client: TestClient, world: World
) -> None:
    person = world.add_user()
    body = {'email': person.email, 'password': PASSWORD}
    assert client.post(LOGIN, json=body, headers=HEADERS).status_code == 200
    assert (
        client.post(LOGIN, json=body, headers={'sec-fetch-site': 'same-origin'}).status_code == 200
    )


def test_a_cross_site_post_with_the_cookie_does_nothing(client: TestClient, world: World) -> None:
    person = world.add_user()
    token = (
        client.post(LOGIN, json={'email': person.email, 'password': PASSWORD}, headers=HEADERS)
        .headers['set-cookie']
        .split(';')[0]
        .split('=', 1)[1]
    )
    answer = client.post(
        '/curation/auth/logout',
        headers={**cookie_header(token), 'origin': 'https://evil.example.test'},
    )
    assert answer.status_code == 403
    assert not any(row['revoked_at'] for row in world.sessions.values())


def test_a_get_with_the_cookie_is_exempt(client: TestClient, world: World) -> None:
    person = world.add_user()
    token = (
        client.post(LOGIN, json={'email': person.email, 'password': PASSWORD}, headers=HEADERS)
        .headers['set-cookie']
        .split(';')[0]
        .split('=', 1)[1]
    )
    answer = client.get(
        '/curation/auth/session',
        headers={**cookie_header(token), 'origin': 'https://evil.example.test'},
    )
    assert answer.status_code == 200
