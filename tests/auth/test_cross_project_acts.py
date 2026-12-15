"""The acts that cross projects stay inside one person's projects (INTERFACE section 9).

Offline: the copies an erasure walks, the grants a calendar revoke looks at and a model share. The database
tier is ``tests/db/test_membership_isolation.py``.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.db.repos.projects import ProjectRow
from src.db.session import bind_user_actor, system_actor
from tests._fake_args import fake_as, fake_session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PERSON, OTHER = 2, 3


# --- the copies an erasure walks --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_erasure_run_for_a_person_walks_only_the_projects_they_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.erasure import copies

    mine, theirs, library = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

    def row(project: uuid.UUID, key: int) -> Any:
        return SimpleNamespace(
            project_id=project, photo_key=key, image_id=uuid.uuid4(), made_by_combine=True
        )

    async def find_copies(_s: Any, slug: str, _ids: Any) -> list[Any]:
        return [row(mine, 1), row(theirs, 2)] if slug == 'library' else []

    async def projects(_s: Any, ids: Any) -> dict[uuid.UUID, Any]:
        return {i: SimpleNamespace(slug=f'p-{i}') for i in ids}

    async def plan(_s: Any, _copies: Any) -> Any:
        return SimpleNamespace(stay={})

    async def owned(_s: Any, person: int) -> frozenset[uuid.UUID]:
        assert person == PERSON
        return frozenset({mine, library})

    monkeypatch.setattr(copies.repo, 'find_copies', find_copies)
    monkeypatch.setattr(copies, '_projects', projects)
    monkeypatch.setattr(copies.kept, 'plan_kept_copies', plan)
    monkeypatch.setattr(copies.project_members, 'owned_project_ids', owned)
    library_row = fake_as(ProjectRow, SimpleNamespace(slug='library', id=library))

    with bind_user_actor(PERSON):
        layers = await copies.plan_copies(fake_session(), library_row, [uuid.uuid4()])
    assert [c.project_id for layer in layers for c in layer.copies] == [mine]
    with system_actor('test'):
        layers = await copies.plan_copies(fake_session(), library_row, [uuid.uuid4()])
    assert {c.project_id for layer in layers for c in layer.copies} == {mine, theirs}


# --- the grants a calendar revoke looks at ----------------------------------------------------------


@pytest.mark.asyncio
async def test_a_calendar_revoke_for_a_person_looks_at_their_own_projects_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.library.calendar import grants

    mine = uuid.uuid4()
    asked: list[Any] = []

    @asynccontextmanager
    async def session() -> AsyncIterator[None]:
        yield None

    @asynccontextmanager
    async def transaction(_s: Any, _reason: str) -> AsyncIterator[None]:
        yield None

    async def owned(_s: Any, person: int) -> frozenset[uuid.UUID]:
        return frozenset({mine}) if person == PERSON else frozenset()

    async def held(_s: Any, _subject: str, _key: int | None, *, in_projects: Any) -> bool:
        asked.append(in_projects)
        return False

    monkeypatch.setattr(grants, 'async_session_factory', lambda: session)
    monkeypatch.setattr(grants, 'deployment_tx', transaction)
    monkeypatch.setattr(grants.project_members, 'owned_project_ids', owned)
    monkeypatch.setattr(grants.repo, 'subject_is_held', held)
    with bind_user_actor(PERSON):
        assert await grants.held_elsewhere('sub', 1) is False
    with system_actor('test'):
        assert await grants.held_elsewhere('sub', 1) is False
    assert asked == [frozenset({mine}), None]


# --- a model share ----------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_person_cannot_share_a_model_with_another_persons_project(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.projects import membership
    from src.services.training import model_registry

    mine, owner_project, theirs = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

    async def owned() -> frozenset[uuid.UUID]:
        return frozenset({mine, owner_project})

    monkeypatch.setattr(membership, 'owned_by_actor', owned)
    with pytest.raises(model_registry.ModelShareOtherOwnerError):
        await model_registry.require_consumers_owned('m', [mine, theirs], owner_project)
    await model_registry.require_consumers_owned('m', [mine, owner_project], owner_project)
    monkeypatch.setattr(membership, 'owned_by_actor', _no_person)
    await model_registry.require_consumers_owned('m', [mine, theirs], owner_project)


async def _no_person() -> None:
    return None


@pytest.mark.asyncio
async def test_the_share_route_offers_only_the_persons_own_projects_and_names_no_one_elses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.routers.curation import _models_sharing as route
    from src.services.projects import membership
    from src.services.training import model_registry

    cars, vans, theirs = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    records = {
        'cars': SimpleNamespace(slug='cars', id=cars),
        'vans': SimpleNamespace(slug='vans', id=vans),
        'theirs': SimpleNamespace(slug='theirs', id=theirs),
    }
    registry = SimpleNamespace(
        ensure_fresh=_noop,
        snapshot=lambda: records,
        active_projects=lambda: list(records.values()),
    )
    shared_with: list[Any] = []

    async def owns_model(_name: str) -> bool:
        return True

    async def users(_name: str) -> list[tuple[str, str]]:
        return [('vans', 'p'), ('theirs', 'p')]

    async def owned() -> frozenset[uuid.UUID]:
        return frozenset({cars, vans})

    async def set_sharing(_owner: Any, _name: str, *, consumers: Any, **_kw: Any) -> int:
        shared_with.append(sorted(consumers, key=str))
        return 5

    monkeypatch.setattr('src.services.training.promoted_models.project_owns_model', owns_model)
    monkeypatch.setattr(route, 'active_detector_users', users)
    monkeypatch.setattr(route, 'get_project_registry', lambda: registry)
    monkeypatch.setattr(route, 'current_project_id', lambda: cars)
    monkeypatch.setattr(route, 'get_curation_config', lambda: SimpleNamespace(project_slug='cars'))
    monkeypatch.setattr(membership, 'owned_by_actor', owned)
    monkeypatch.setattr(model_registry, 'set_sharing', set_sharing)
    answer = await route.set_model_sharing(
        'm', route.ModelSharingRequest(shared=True, expected_revision=1)
    )
    assert shared_with == [[vans]]
    assert [u.project for u in answer.used_by] == ['vans']


async def _noop() -> None:
    return None
