"""A person reaches only the projects they own (chapter 13, lane L-MEM, INTERFACE sections 7 and 9).

Offline: the registry is a frozen snapshot and ``member_role`` reads a dictionary instead of PostgreSQL.
The real app serves the routes; ``authenticate`` is replaced by a fake that sets a principal and binds the
person as the database actor, as the real dependency does. No ``from __future__ import annotations``:
FastAPI reads ``request: Request`` from the real annotation.
"""

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from src.app import factory
from src.config.curation_accessors import base_curation_config
from src.config.projects import ProjectRecord, ProjectStatus, resources_for_new
from src.core.auth import Principal
from src.core.db_session import get_db
from src.db.session import bind_user_actor, system_actor
from src.domain.access import SCOPES, Role
from src.services.projects import membership
from src.services.projects.registry import ProjectRegistry, set_project_registry


PERSON, ADMIN, OTHER = 2, 3, 4
IDS = {
    name: uuid.uuid4()
    for name in ('mine', 'mine_two', 'theirs', 'theirs_building', 'mine_building')
}
OWNERS = {
    'mine': PERSON,
    'mine_two': PERSON,
    'mine_building': PERSON,
    'theirs': OTHER,
    'theirs_building': OTHER,
}
NOT_FOUND = 'project_not_found'


def _record(slug: str, status: ProjectStatus = 'active') -> ProjectRecord:
    now = datetime.now(UTC).isoformat()
    return ProjectRecord(
        slug=slug,
        display_name=slug,
        description='',
        status=status,
        revision=1,
        created_at=now,
        updated_at=now,
        origin=None,
        resources=resources_for_new(slug, base_curation_config()),
        id=IDS[slug],
    )


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[uuid.UUID, int]]:
    """The registry holds every project of every person; ``member_role`` answers from ``OWNERS`` and
    records each read, so a test sees whether the database was asked."""

    class _NoDatabase:
        def read_revision(self) -> int:
            raise ConnectionError('offline')

        def read_all(self) -> Any:
            raise ConnectionError('offline')

        def read_one(self, _slug: str) -> Any:
            raise ConnectionError('offline')

    registry = ProjectRegistry(_NoDatabase())
    registry._by_slug = {
        slug: _record(slug, 'building' if slug.endswith('_building') else 'active') for slug in IDS
    }

    async def fresh(_self: object) -> None:
        return None

    monkeypatch.setattr(registry, 'ensure_fresh', fresh.__get__(registry))
    registry._refreshed = True
    set_project_registry(registry)
    asked: list[tuple[uuid.UUID, int]] = []

    async def member_role(project_id: uuid.UUID, user_key: int) -> str | None:
        asked.append((project_id, user_key))
        slug = next(s for s, i in IDS.items() if i == project_id)
        return 'owner' if OWNERS[slug] == user_key else None

    monkeypatch.setattr(membership, 'member_role', member_role)
    return asked


def _principal(
    user_key: int, *, role: Role = 'user', project: uuid.UUID | None = None
) -> Principal:
    return Principal(
        kind='user',
        scopes=frozenset(SCOPES),
        user_key=user_key,
        role=role,
        session_key=user_key,
        project_id=project,
    )


def _client(
    monkeypatch: pytest.MonkeyPatch, principal: Principal, *, system: bool = False
) -> TestClient:
    async def authenticate(request: Request) -> AsyncIterator[None]:
        request.state.principal = principal
        request.state.session_record = None
        if system:
            with system_actor('test: a service key'):
                yield
        else:
            assert principal.user_key is not None
            with bind_user_actor(principal.user_key):
                yield

    monkeypatch.setattr(factory, 'authenticate', authenticate)
    app = factory.create_app()

    async def no_session() -> AsyncIterator[None]:
        yield None

    app.dependency_overrides[get_db] = no_session
    return TestClient(app, raise_server_exceptions=False)


def person(monkeypatch: pytest.MonkeyPatch, **kw: Any) -> TestClient:
    return _client(monkeypatch, _principal(PERSON, **kw))


def _refused(response: Any) -> bool:
    return response.status_code == 404 and response.json()['detail']['error'] == NOT_FOUND


SCOPED = '/curation/projects/{}/events/stats'
GLOBAL_ROUTES: list[tuple[str, str, dict[str, Any] | None]] = [
    ('GET', '/curation/projects/{}', None),
    ('PATCH', '/curation/projects/{}', {'expected_revision': 1, 'display_name': 'x'}),
    ('POST', '/curation/projects/{}/archive', {'expected_revision': 1}),
    ('POST', '/curation/projects/{}/unarchive', {'expected_revision': 1}),
    ('POST', '/curation/projects/{}/clone_settings', {'from': 'mine_two', 'expected_revision': 1}),
    ('DELETE', '/curation/projects/{}', None),
    ('GET', '/curation/projects/{}/stats', None),
    ('GET', SCOPED, None),
]


@pytest.mark.parametrize(('method', 'path', 'body'), GLOBAL_ROUTES)
def test_a_person_who_is_not_a_member_gets_the_answer_of_a_project_that_does_not_exist(
    reads: list[Any],
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
    body: dict[str, Any] | None,
) -> None:
    client = person(monkeypatch)
    other = client.request(method, path.format('theirs'), json=body)
    missing = client.request(method, path.format('nothing_here'), json=body)
    assert _refused(other), other.text
    assert _refused(missing), missing.text
    assert other.json()['detail']['message'].replace('theirs', 'X') == (
        missing.json()['detail']['message'].replace('nothing_here', 'X')
    )


@pytest.mark.parametrize(('method', 'path', 'body'), GLOBAL_ROUTES)
def test_an_admin_is_not_a_member_of_other_peoples_projects_either(
    reads: list[Any],
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
    body: dict[str, Any] | None,
) -> None:
    client = _client(monkeypatch, _principal(ADMIN, role='admin'))
    assert _refused(client.request(method, path.format('mine'), json=body))


@pytest.mark.parametrize(('method', 'path', 'body'), GLOBAL_ROUTES)
def test_the_owner_gets_past_the_membership_check(
    reads: list[Any],
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
    body: dict[str, Any] | None,
) -> None:
    client = person(monkeypatch)
    response = client.request(method, path.format('mine'), json=body)
    assert not (response.status_code == 404 and _refused(response)), response.text
    assert (IDS['mine'], PERSON) in reads


def test_a_project_being_built_answers_409_to_its_owner_and_404_to_everyone_else(
    reads: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    client = person(monkeypatch)
    assert client.get(SCOPED.format('mine_building')).status_code == 409
    assert _refused(client.get(SCOPED.format('theirs_building')))


def test_a_clone_source_of_another_person_is_refused_like_a_missing_project(
    reads: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    client = person(monkeypatch)
    body = {'from': 'theirs', 'expected_revision': 1}
    assert _refused(client.post('/curation/projects/mine/clone_settings', json=body))
    create = client.post(
        '/curation/projects',
        json={'slug': 'fresh', 'display_name': 'Fresh', 'clone_settings_from': 'theirs'},
    )
    assert _refused(create)


def test_the_project_list_is_asked_for_the_acting_persons_projects_only(
    reads: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.routers.curation import projects as router

    seen: list[int | None] = []

    async def fetch_page(_session: Any, *, member_of: int | None = None, **_: Any) -> Any:
        seen.append(member_of)
        return [], None, 0

    async def counts(_session: Any, _records: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(router.projects_listing, 'fetch_page', fetch_page)
    monkeypatch.setattr(router, 'project_counts', counts)
    assert person(monkeypatch).get('/curation/projects').status_code == 200
    assert (
        _client(monkeypatch, _principal(ADMIN, role='admin')).get('/curation/projects').status_code
        == 200
    )
    assert seen == [PERSON, ADMIN]


def test_a_key_limited_to_one_library_reaches_that_library_only(
    reads: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    client = person(monkeypatch, project=IDS['mine'])
    assert not _refused(client.get(SCOPED.format('mine')))
    own_other = client.get(SCOPED.format('mine_two'))
    assert _refused(own_other), own_other.text
    assert _refused(client.get('/curation/projects/mine_two'))
    assert _refused(client.get(SCOPED.format('theirs')))


def test_a_limited_key_cannot_learn_that_another_project_is_being_built(
    reads: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    client = person(monkeypatch, project=IDS['mine'])
    assert _refused(client.get(SCOPED.format('mine_building')))


def test_a_service_key_acts_as_the_system_and_is_not_a_member_of_anything(
    reads: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    service = Principal(kind='service', scopes=frozenset(SCOPES), service_name='detector')
    client = _client(monkeypatch, service, system=True)
    assert client.get(SCOPED.format('theirs')).status_code == 200
    assert reads == []


@pytest.mark.asyncio
async def test_the_core_library_answers_404_to_everyone_but_its_owner(
    reads: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import HTTPException

    from src.routers.core_binding import bind_core
    from src.services.projects.registry import get_project_registry

    IDS['core'] = uuid.uuid4()
    OWNERS['core'] = PERSON
    monkeypatch.setitem(get_project_registry()._by_slug, 'core', _record('core'))
    request = Request({'type': 'http', 'method': 'GET', 'headers': []})
    try:
        with bind_user_actor(PERSON):
            assert (await bind_core(request)).slug == 'core'
        with bind_user_actor(OTHER), pytest.raises(HTTPException) as refused:
            await bind_core(request)
    finally:
        del IDS['core'], OWNERS['core']
    assert refused.value.status_code == 404
    detail = refused.value.detail
    assert isinstance(detail, dict)
    assert detail['error'] == NOT_FOUND
