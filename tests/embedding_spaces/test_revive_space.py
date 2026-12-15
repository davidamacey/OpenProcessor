"""``spaces.revive_space``: a retired space becomes a pending candidate (the build job empties its table).

The repository and the transaction are stand-ins; the real round trip (same row, one epoch bump per
flip, two revivers, the live limit) runs in ``test_switch_db.py``.
"""

from __future__ import annotations

import dataclasses
from contextlib import asynccontextmanager
from typing import Any

import pytest

from src.domain.embedding_spaces import (
    MAX_LIVE_SPACES_PER_TARGET,
    EmbeddingSpaceError,
    Role,
    Status,
    Target,
)
from src.services.embedding_spaces import spaces
from tests._fake_args import fake_session
from tests.embedding_spaces._switch_world import KEY_CLIP, PROJECT, space


class _Repo:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, row: Any, live: int = 0) -> None:
        self.row = row
        self.live = live
        self.moves: list[Status] = []
        self.roles: list[Role] = []
        self.order: list[str] = []

        async def get_space(*_a: Any, **_k: Any) -> Any:
            return self.row

        async def count_live_spaces(*_a: Any, **_k: Any) -> int:
            return self.live

        async def move_status(_s: Any, _id: Any, *, expected: Status, to: Status, **_k: Any) -> Any:
            if self.row.status is not expected:
                return None
            self.order.append('move')
            self.moves.append(to)
            self.row = dataclasses.replace(self.row, status=to, revision=self.row.revision + 1)
            return self.row

        async def set_role(_s: Any, _id: Any, *, expected_revision: int, role: Role) -> Any:
            if self.row.revision != expected_revision:
                return None
            self.roles.append(role)
            self.row = dataclasses.replace(self.row, role=role, revision=self.row.revision + 1)
            return self.row

        @asynccontextmanager
        async def project_tx(*_a: Any, **_k: Any) -> Any:
            yield

        monkeypatch.setattr(spaces.repo, 'get_space', get_space)
        monkeypatch.setattr(spaces.repo, 'count_live_spaces', count_live_spaces)
        monkeypatch.setattr(spaces.repo, 'move_status', move_status)
        monkeypatch.setattr(spaces.repo, 'set_role', set_role)
        monkeypatch.setattr(spaces, 'project_tx', project_tx)


async def _revive(world: _Repo) -> Any:
    return await spaces.revive_space(
        fake_session(object()),
        PROJECT,
        target=Target.FRAME,
        key=KEY_CLIP,
    )


@pytest.mark.asyncio
async def test_a_retired_space_becomes_a_pending_candidate_without_touching_its_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _Repo(
        monkeypatch, space(Target.FRAME, KEY_CLIP, role=Role.OPTIONAL, status=Status.RETIRED)
    )
    revived = await _revive(world)
    assert (revived.status, revived.role) == (Status.PENDING, Role.CANDIDATE)
    assert world.order == ['move'], 'the build job empties the table, not the revive'


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [Status.READY, Status.RETIRING, Status.PENDING, Status.FAILED])
async def test_a_space_that_is_not_retired_is_refused_and_its_table_left_alone(
    monkeypatch: pytest.MonkeyPatch, status: Status
) -> None:
    world = _Repo(monkeypatch, space(Target.FRAME, KEY_CLIP, status=status))
    with pytest.raises(EmbeddingSpaceError) as err:
        await _revive(world)
    assert err.value.code == 'embedding_space_state'
    assert world.order == []


@pytest.mark.asyncio
async def test_a_target_at_the_live_limit_refuses_the_revive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _Repo(
        monkeypatch,
        space(Target.FRAME, KEY_CLIP, status=Status.RETIRED),
        live=MAX_LIVE_SPACES_PER_TARGET,
    )
    with pytest.raises(EmbeddingSpaceError) as err:
        await _revive(world)
    assert err.value.code == 'embedding_space_limit'
    assert world.moves == []


@pytest.mark.asyncio
async def test_the_loser_of_two_revivers_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both read the retired row; the other one moved it first, so the status fence refuses."""
    world = _Repo(monkeypatch, space(Target.FRAME, KEY_CLIP, status=Status.RETIRED))
    stale = world.row
    first = await _revive(world)
    assert first.status is Status.PENDING

    async def get_stale(*_a: Any, **_k: Any) -> Any:
        return stale

    monkeypatch.setattr(spaces.repo, 'get_space', get_stale)
    with pytest.raises(EmbeddingSpaceError) as err:
        await _revive(world)
    assert err.value.code == 'embedding_space_state'
    assert world.moves == [Status.PENDING]


@pytest.mark.asyncio
async def test_a_revive_never_opens_the_vector_role(monkeypatch: pytest.MonkeyPatch) -> None:
    """The revive runs in the API process, which holds no ``op_vector`` password."""
    from src.services.embedding_spaces import ddl
    from src.services.vector_index import build

    def refuse(*_a: Any, **_k: Any) -> Any:
        raise AssertionError('the API process must not open the op_vector role')

    monkeypatch.setattr(ddl, 'new_vector_async_engine', refuse)
    monkeypatch.setattr(build, 'new_vector_async_engine', refuse)
    world = _Repo(
        monkeypatch, space(Target.FRAME, KEY_CLIP, role=Role.OPTIONAL, status=Status.RETIRED)
    )
    assert (await _revive(world)).status is Status.PENDING
