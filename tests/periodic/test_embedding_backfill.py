"""``op.periodic.embedding_backfill``: a backfill is started for each ready space that is not primary and has a hole,
and for no other (offline: the reads and the start are recorders).
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.domain.embedding_spaces import Role, Status, Target
from src.services.embedding_spaces.reindex import ReindexMode
from src.services.periodic import embedding_backfill as tick


PROJECT = uuid.UUID(int=9)


def space(
    key: str,
    *,
    role: Role = Role.OPTIONAL,
    status: Status = Status.READY,
    target: Target = Target.FRAME,
) -> Any:
    return SimpleNamespace(
        id=uuid.uuid5(PROJECT, key), space_key=key, role=role, status=status, target=target
    )


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {'spaces': [], 'missing': set(), 'started': [], 'busy': set()}

    @asynccontextmanager
    async def session():
        yield object()

    @asynccontextmanager
    async def scope(_session: Any, _project: uuid.UUID):
        yield

    async def listing(_s: Any, _p: uuid.UUID, *, live_only: bool = False) -> list[Any]:
        assert live_only
        return state['spaces']

    async def has_missing(_s: Any, _p: uuid.UUID, found: Any) -> bool:
        return found.space_key in state['missing']

    async def build_again(_s: Any, project: uuid.UUID, _capacity: Any, **kw: Any) -> None:
        if kw['key'] in state['busy']:
            raise RequestRejectedError(409, {'error': 'job_busy'})
        state['started'].append((project, kw))

    monkeypatch.setattr(tick, 'async_session_factory', lambda: session)
    monkeypatch.setattr(tick, 'project_tx', scope)
    monkeypatch.setattr(tick, 'list_spaces', listing)
    monkeypatch.setattr(tick, 'has_missing', has_missing)
    monkeypatch.setattr(tick.start, 'build_again', build_again)
    return state


@pytest.mark.asyncio
async def test_a_backfill_starts_for_each_ready_non_primary_space_with_a_hole(
    world: dict[str, Any],
) -> None:
    world['spaces'] = [
        space('second-frame'),
        space('box-b', target=Target.BOX),
        space('candidate', role=Role.CANDIDATE),
    ]
    world['missing'] = {'second-frame', 'box-b', 'candidate'}

    started = await tick.backfill_project(PROJECT, slot=7)

    assert started == ['second-frame', 'box-b', 'candidate']
    assert [(kw['target'], kw['key'], kw['mode']) for _, kw in world['started']] == [
        (Target.FRAME, 'second-frame', ReindexMode.BACKFILL),
        (Target.BOX, 'box-b', ReindexMode.BACKFILL),
        (Target.FRAME, 'candidate', ReindexMode.BACKFILL),
    ]
    assert world['started'][0][1]['idempotency_key'] == (
        f'embedding_backfill:{uuid.uuid5(PROJECT, "second-frame")}:7'
    )
    assert world['started'][0][1]['requested_by'] == 'beat'


@pytest.mark.asyncio
async def test_nothing_starts_for_a_primary_space_a_space_that_is_not_ready_or_one_with_no_hole(
    world: dict[str, Any],
) -> None:
    world['spaces'] = [
        space('primary', role=Role.PRIMARY),
        space('building', status=Status.BUILDING),
        space('failed', status=Status.FAILED),
        space('retiring', status=Status.RETIRING),
        space('whole'),
        space('faces', target=Target.FACE),
        space('video', target=Target.VIDEO_FRAME),
    ]
    world['missing'] = {'primary', 'building', 'failed', 'retiring', 'faces', 'video'}

    assert await tick.backfill_project(PROJECT, slot=1) == []
    assert world['started'] == []


@pytest.mark.asyncio
async def test_a_space_whose_job_is_live_waits_for_the_next_tick_and_the_others_still_start(
    world: dict[str, Any],
) -> None:
    world['spaces'] = [space('busy'), space('free')]
    world['missing'] = {'busy', 'free'}
    world['busy'] = {'busy'}

    assert await tick.backfill_project(PROJECT, slot=1) == ['free']


@pytest.mark.asyncio
async def test_a_refusal_other_than_busy_is_raised(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    world['spaces'] = [space('one')]
    world['missing'] = {'one'}

    async def refuse(*_a: Any, **_k: Any) -> None:
        raise RequestRejectedError(409, {'error': 'embedding_space_state'})

    monkeypatch.setattr(tick.start, 'build_again', refuse)
    with pytest.raises(RequestRejectedError):
        await tick.backfill_project(PROJECT, slot=1)
