"""A frame flip queues the library meanings build; a busy or off start is not an error."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.core.exceptions import RequestRejectedError
from src.domain.embedding_spaces import Target
from src.services.embedding_spaces import dependents
from src.services.jobs.service import Outbox


def _primary(target: Target) -> Any:
    return cast('Any', SimpleNamespace(target=target, vector_field='v'))


OUTBOX = Outbox()
LOADED: Any = object()


async def _queue(project: Any, target: Target) -> list[str]:
    return await dependents.queue_dependents(
        cast('Any', None),
        project,
        _primary(target),
        requested_by='t',
        outbox=OUTBOX,
        meanings_set=LOADED,
    )


@pytest.fixture(autouse=True)
def _current(monkeypatch: pytest.MonkeyPatch) -> None:
    async def current(_s: Any, _project: Any, loaded: Any) -> Any:
        assert loaded is LOADED, 'the document read before the transaction is the one scored'
        return 'current'

    monkeypatch.setattr(dependents.meanings_status, 'current', current)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    async def start_job(_s: Any, kind: str, *_a: Any, **_k: Any) -> None:
        calls.append(kind)

    async def reseed(_s: Any, _project: Any, _primary: Any) -> None:
        calls.append('reseed_near_dup_cut')

    monkeypatch.setattr(dependents, 'start_job', start_job)
    monkeypatch.setattr(dependents, '_reseed_near_dup_cut', reseed)
    return calls


@pytest.mark.asyncio
async def test_a_frame_flip_queues_the_meanings_build(
    started: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    project = uuid.uuid4()
    seen: list[Any] = []

    async def enqueue_build(_s: Any, p: Any, cur: Any, outbox: Any) -> str:
        seen.append((p, cur, outbox))
        return 'job'

    monkeypatch.setattr(dependents, 'enqueue_meanings_build', enqueue_build)
    queued = await _queue(project, Target.FRAME)
    assert queued == ['near_dup_score', 'library_meanings_build']
    assert seen == [(project, 'current', OUTBOX)]
    assert started == ['reseed_near_dup_cut', 'near_dup_score']


@pytest.mark.asyncio
@pytest.mark.parametrize('error', ['job_busy', 'meanings_off'])
async def test_a_refused_meanings_start_is_not_an_error(
    started: list[str], monkeypatch: pytest.MonkeyPatch, error: str
) -> None:
    async def refuse(*_a: Any, **_k: Any) -> str:
        raise RequestRejectedError(409, {'error': error})

    monkeypatch.setattr(dependents, 'enqueue_meanings_build', refuse)
    assert await _queue(uuid.uuid4(), Target.FRAME) == ['near_dup_score']


@pytest.mark.asyncio
async def test_another_refusal_propagates(
    started: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(*_a: Any, **_k: Any) -> str:
        raise RequestRejectedError(422, {'error': 'validation_failed'})

    monkeypatch.setattr(dependents, 'enqueue_meanings_build', refuse)
    with pytest.raises(RequestRejectedError):
        await _queue(uuid.uuid4(), Target.FRAME)


@pytest.mark.asyncio
async def test_an_item_flip_does_not_touch_meanings(
    started: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def cluster(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(dependents, 'start_cluster_run', cluster)
    # enqueue_meanings_build is not patched: it must not be called for ITEM (it would hit the DB)
    await _queue(uuid.uuid4(), Target.ITEM)
    assert 'reseed_near_dup_cut' not in started
