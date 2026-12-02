"""``authenticate`` binds the principal as the database actor for the whole request (INTERFACE section 7)."""

from __future__ import annotations

import pytest
from _client import HEADERS, cookie_header
from _world import PASSWORD, World
from fastapi import APIRouter
from fastapi.testclient import TestClient

from src.app.factory import create_app
from src.core.auth import Principal, _database_actor
from src.db.session import current_actor


pytestmark = pytest.mark.real_auth


def test_a_person_acts_as_themselves_and_a_service_key_as_the_system() -> None:
    person = Principal(kind='user', scopes=frozenset(), user_key=7)
    with _database_actor(person):
        actor = current_actor()
        assert actor is not None
        assert (actor.kind, actor.user_key) == ('user', 7)
    service = Principal(
        kind='service', scopes=frozenset({'events.publish'}), service_name='detection-worker'
    )
    with _database_actor(service):
        actor = current_actor()
        assert actor is not None
        assert actor.kind == 'system'
        assert 'detection-worker' in (actor.reason or '')
    before = current_actor()
    with _database_actor(None):
        assert current_actor() == before


def test_the_endpoint_sees_the_signed_in_person_as_the_actor(
    client: TestClient, world: World
) -> None:
    """The actor is set by the async dependency, so it reaches an ``async def`` endpoint's context."""
    seen: list[tuple[str, int | None]] = []
    probe = APIRouter()

    @probe.get('/curation/auth/_actor_probe')
    async def actor_probe() -> dict[str, bool]:
        actor = current_actor()
        assert actor is not None
        seen.append((actor.kind, actor.user_key))
        return {'ok': True}

    from src.routers import _access

    world.add_user()
    person = world.add_user()
    token = (
        client.post(
            '/curation/auth/login',
            json={'email': person.email, 'password': PASSWORD},
            headers=HEADERS,
        )
        .headers['set-cookie']
        .split(';')[0]
        .split('=', 1)[1]
    )
    fresh = create_app()
    fresh.include_router(probe)
    _access.ROUTE_ACCESS[('GET', '/curation/auth/_actor_probe')] = 'user'
    try:
        answer = TestClient(fresh, raise_server_exceptions=False).get(
            '/curation/auth/_actor_probe', headers=cookie_header(token)
        )
    finally:
        del _access.ROUTE_ACCESS[('GET', '/curation/auth/_actor_probe')]
    assert answer.status_code == 200, answer.text
    assert seen == [('user', person.user_key)]
