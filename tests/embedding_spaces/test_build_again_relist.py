"""A ``relist`` run needs no estimate of new vectors: it only rebuilds the index of a ready space's table.

``op.periodic.embedding_backfill`` relists every ready space whose index is missing or outgrown, the face
space of a library included. The estimate of ``build_again`` counts the subjects of the record, and a face
space has none (``count_subjects``: "a space of target face is not filled from the record"), so the relist of
a face space was refused ``embedding_capacity_unknown`` on every tick, a traceback each time. Offline: the
space read and the job start are recorders.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import pytest

from src.domain.embedding_spaces import EmbeddingSpaceError, Role, Target
from src.services.embedding_spaces import start
from src.services.embedding_spaces.reindex import ReindexMode
from tests._fake_args import fake_session
from tests.embedding_spaces._switch_world import KEY_PE_FRAME, PROJECT, space


class _NoRecordCapacity:
    """What ``RecordCapacity`` does for a target the record does not fill: the read itself fails."""

    def __init__(self) -> None:
        self.asked: list[Target] = []

    async def doc_count(self, target: Target) -> int:
        self.asked.append(target)
        msg = f'a space of target {target.value} is not filled from the record'
        raise ValueError(msg)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []
    row = space(Target.FACE, KEY_PE_FRAME, role=Role.PRIMARY)

    async def get_space(*_a: Any, **_k: Any) -> Any:
        return row

    @asynccontextmanager
    async def project_tx(*_a: Any, **_k: Any) -> Any:
        yield

    async def fake_start(_s: Any, _p: Any, found: Any, mode: ReindexMode, **kw: Any) -> str:
        seen.append({'space': found.space_key, 'mode': mode, **kw})
        return 'started'

    monkeypatch.setattr(start.repo, 'get_space', get_space)
    monkeypatch.setattr(start, 'project_tx', project_tx)
    monkeypatch.setattr(start, '_start', fake_start)
    return seen


async def _again(capacity: _NoRecordCapacity, mode: ReindexMode) -> Any:
    return await start.build_again(
        fake_session(object()),
        PROJECT,
        capacity,
        target=Target.FACE,
        key=KEY_PE_FRAME,
        mode=mode,
        batch_size=64,
        idempotency_key='k',
        requested_by='t',
    )


@pytest.mark.asyncio
async def test_a_relist_of_a_space_the_record_does_not_fill_starts_without_an_estimate(
    started: list[dict[str, Any]],
) -> None:
    capacity = _NoRecordCapacity()

    assert await _again(capacity, ReindexMode.RELIST) == 'started'

    assert capacity.asked == []
    assert started[0]['mode'] is ReindexMode.RELIST
    assert started[0]['estimate'] is None


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', [ReindexMode.BUILD, ReindexMode.BACKFILL])
async def test_a_build_or_backfill_of_a_space_the_record_does_not_fill_is_still_refused(
    started: list[dict[str, Any]], mode: ReindexMode
) -> None:
    capacity = _NoRecordCapacity()

    with pytest.raises(EmbeddingSpaceError) as err:
        await _again(capacity, mode)

    assert err.value.code == 'embedding_capacity_unknown'
    assert capacity.asked == [Target.FACE]
    assert started == []
