"""A route of a project answers 404 ``project_not_found`` to a person who may not reach the project, before
any scope or class refusal, so no answer tells that the project exists (chapter 13 finding P13-5).

Offline, over the real ``authenticate``: the registry is a snapshot and ``member_role`` reads a dictionary.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pytest
from test_key_auth import _make_key

from src.config.curation_accessors import base_curation_config
from src.config.projects import ProjectRecord, resources_for_new
from src.services.projects import membership
from src.services.projects.registry import ProjectRegistry, set_project_registry


if TYPE_CHECKING:
    from _world import World
    from fastapi.testclient import TestClient

pytestmark = pytest.mark.real_auth
THEIRS = 'theirs'
MINE = 'mine'
IDS = {THEIRS: uuid.uuid4(), MINE: uuid.uuid4()}
PUBLISH = {'type': 'crop.classified'}


def _record(slug: str) -> ProjectRecord:
    now = datetime.now(UTC).isoformat()
    return ProjectRecord(
        slug=slug,
        display_name=slug,
        description='',
        status='active',
        revision=1,
        created_at=now,
        updated_at=now,
        origin=None,
        resources=resources_for_new(slug, base_curation_config()),
        id=IDS[slug],
    )


@pytest.fixture
def members(world: World, monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Two projects; the person ``world.add_user()`` makes owns ``mine`` only."""
    person = world.add_user()

    class _NoDatabase:
        def read_revision(self) -> int:
            raise ConnectionError('offline')

        def read_all(self) -> Any:
            raise ConnectionError('offline')

        def read_one(self, _slug: str) -> Any:
            raise ConnectionError('offline')

    registry = ProjectRegistry(_NoDatabase())
    registry._by_slug = {slug: _record(slug) for slug in IDS}

    async def fresh(_self: object) -> None:
        return None

    monkeypatch.setattr(registry, 'ensure_fresh', fresh.__get__(registry))
    registry._refreshed = True
    set_project_registry(registry)

    async def member_role(project_id: uuid.UUID, user_key: int) -> str | None:
        return 'owner' if project_id == IDS[MINE] and user_key == person.user_key else None

    monkeypatch.setattr(membership, 'member_role', member_role)
    return {'person': person.user_key}


def _publish(client: TestClient, key: str, slug: str) -> tuple[int, str]:
    answer = client.post(
        f'/curation/projects/{slug}/events/publish',
        json=PUBLISH,
        headers={'authorization': f'Bearer {key}'},
    )
    return answer.status_code, answer.json()['detail']['error']


def test_a_person_with_no_access_to_the_project_gets_404_not_a_scope_refusal(
    client: TestClient, world: World, members: dict[str, int]
) -> None:
    key = _make_key(world, members['person'], ['curation.write'])
    assert _publish(client, key, THEIRS) == (404, 'project_not_found')
    assert _publish(client, key, 'no-such-project') == (404, 'project_not_found')


def test_the_scope_is_still_refused_for_a_person_who_may_reach_the_project(
    client: TestClient, world: World, members: dict[str, int]
) -> None:
    key = _make_key(world, members['person'], ['curation.write'])
    assert _publish(client, key, MINE) == (403, 'scope_missing')


def test_a_service_key_without_the_scope_is_refused_whatever_the_project(
    client: TestClient, world: World, members: dict[str, int]
) -> None:
    key = _make_key(world, None, ['curation.write'])
    assert _publish(client, key, THEIRS) == (403, 'scope_missing')
