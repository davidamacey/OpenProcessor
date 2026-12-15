"""The flip and the jobs that follow it are one unit: queued inside the flip's transaction, sent
after its commit, and never when the flip is refused or an error comes first.

The flip, the job starts and the broker are stand-ins that record their order (the real rows run in
``test_promotion_db.py``); what is proved here is the order and who is asked what.
"""

from __future__ import annotations

import dataclasses
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.config.project_context import ProjectNotBoundError, bind_project
from src.config.projects import ProjectRecord
from src.core.exceptions import RequestRejectedError
from src.domain.embedding_spaces import EmbeddingSpaceError, Status, Target
from src.services.embedding_spaces import flip, promotion
from src.services.jobs.service import Outbox
from tests._fake_args import fake_as, fake_session
from tests.embedding_spaces._switch_world import KEY_CLIP, PROJECT, TARGETS, pe_primaries, space


OLD = {s.target: dataclasses.replace(s, status=Status.RETIRING) for s in pe_primaries()}
LOADED: Any = object()
KEYS = [(t, KEY_CLIP) for t in TARGETS]


class _World:
    """Everything the promotion calls, in the order it calls it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.events: list[str] = []
        self.hook_error: Exception | None = None
        self.flip_error: EmbeddingSpaceError | None = None
        self.clear_error: RequestRejectedError | None = None
        self.dependent_args: list[Any] = []
        self.previous = True

        async def promote_all(
            session: Any,
            project: Any,
            keys: Any,
            *,
            force: bool,
            retire_previous: bool,
            in_transaction: Any,
        ) -> list[flip.FlipResult]:
            self.events.append(f'flip force={force} retire={retire_previous}')
            if self.flip_error is not None:
                raise self.flip_error
            flipped = [
                flip.FlipResult(
                    space(t, k), OLD.get(t) if retire_previous and self.previous else None, 7
                )
                for t, k in keys
            ]
            await in_transaction(session, flipped)
            self.events.append('commit')
            return flipped

        async def queue_clear(
            _s: Any, _p: Any, row: Any, *, requested_by: str, outbox: Outbox
        ) -> None:
            assert requested_by == 'req'
            assert isinstance(outbox, Outbox)
            self.events.append(f'clear {row.target.value}')
            if self.clear_error is not None:
                raise self.clear_error

        async def queue_dependents(_s: Any, _p: Any, primary: Any, **kw: Any) -> list[str]:
            self.events.append(f'dependents {primary.target.value}')
            self.dependent_args.append(kw)
            if self.hook_error is not None:
                raise self.hook_error
            return []

        async def load_set() -> Any:
            self.events.append('load_set')
            return LOADED

        async def send(_outbox: Outbox, _session: Any, _project: Any) -> None:
            self.events.append('send')

        monkeypatch.setattr(promotion.flip, 'promote_all', promote_all)
        monkeypatch.setattr(promotion.start, 'queue_clear', queue_clear)
        monkeypatch.setattr(promotion, 'queue_dependents', queue_dependents)
        monkeypatch.setattr(promotion.document, 'load_set', load_set)
        monkeypatch.setattr(Outbox, 'send', send)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    return _World(monkeypatch)


def _bound(project: uuid.UUID = PROJECT) -> Any:
    return bind_project(fake_as(ProjectRecord, SimpleNamespace(id=project, slug='lib')))


async def _promote(*, retire_previous: bool = True, keys: Any = KEYS) -> list[flip.FlipResult]:
    return await promotion.promote_and_queue(
        fake_session(object()),
        PROJECT,
        keys,
        force=True,
        retire_previous=retire_previous,
        requested_by='req',
    )


@pytest.mark.asyncio
async def test_the_jobs_are_queued_inside_the_flip_and_sent_only_after_its_commit(
    world: _World,
) -> None:
    with _bound():
        await _promote()
    commit = world.events.index('commit')
    assert world.events[commit:] == ['commit', 'send'], 'nothing is sent before the commit'
    assert world.events[:commit] == [
        'load_set',
        'flip force=True retire=True',
        *(f'clear {t.value}' for t in TARGETS),
        *(f'dependents {t.value}' for t in TARGETS),
    ]
    assert {kw['meanings_set'] for kw in world.dependent_args} == {LOADED}
    assert all(isinstance(kw['outbox'], Outbox) for kw in world.dependent_args)


@pytest.mark.asyncio
async def test_an_error_while_queueing_sends_nothing_and_rolls_the_flip_back(
    world: _World,
) -> None:
    world.hook_error = RequestRejectedError(422, {'error': 'validation_failed'})
    with _bound(), pytest.raises(RequestRejectedError):
        await _promote()
    assert 'commit' not in world.events, 'the error is raised inside the flip transaction'
    assert 'send' not in world.events


@pytest.mark.asyncio
async def test_a_refused_flip_queues_and_sends_nothing(world: _World) -> None:
    world.flip_error = EmbeddingSpaceError('embedding_space_not_ready', 'x')
    with _bound(), pytest.raises(EmbeddingSpaceError):
        await _promote()
    assert world.events == ['load_set', 'flip force=True retire=True']


@pytest.mark.asyncio
async def test_a_clear_that_is_busy_does_not_undo_the_flip(world: _World) -> None:
    """Another job works on the old space: its clear is queued again by the next switch start."""
    world.clear_error = RequestRejectedError(409, {'error': 'job_busy'})
    with _bound():
        flipped = await _promote()
    assert len(flipped) == len(TARGETS)
    assert world.events[-1] == 'send'
    assert sum(e.startswith('dependents') for e in world.events) == len(TARGETS)


@pytest.mark.asyncio
async def test_another_refusal_of_a_clear_propagates(world: _World) -> None:
    world.clear_error = RequestRejectedError(422, {'error': 'validation_failed'})
    with _bound(), pytest.raises(RequestRejectedError):
        await _promote()
    assert 'send' not in world.events


@pytest.mark.asyncio
async def test_a_hand_promote_queues_dependents_but_no_clears(world: _World) -> None:
    with _bound():
        await _promote(retire_previous=False, keys=[(Target.ITEM, KEY_CLIP)])
    assert world.events == [
        'flip force=True retire=False',
        'dependents item',
        'commit',
        'send',
    ], 'no frame target, so the meanings document is not read'


@pytest.mark.unbound
@pytest.mark.asyncio
async def test_an_unbound_context_refuses_before_anything_is_read_or_written(
    world: _World,
) -> None:
    with pytest.raises(ProjectNotBoundError):
        await _promote()
    assert world.events == []


@pytest.mark.asyncio
async def test_another_project_bound_refuses_before_anything_is_read_or_written(
    world: _World,
) -> None:
    with _bound(uuid.uuid4()), pytest.raises(promotion.WrongProjectBoundError):
        await _promote()
    assert world.events == []
