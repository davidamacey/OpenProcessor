"""A ``relist`` run: it rebuilds only the index of a ready space and encodes nothing (offline: the registry,
the run rows and the index are stand-ins)."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.domain.embedding_spaces import EmbeddingSpaceError, Status, Target
from src.services.embedding_spaces import reindex
from src.services.embedding_spaces.reindex import EmbeddingReindexParams, ReindexMode
from tests.embedding_spaces._switch_world import KEY_CLIP, PROJECT, space


if TYPE_CHECKING:
    from src.services.embedding_spaces.reindex import Encoder, ReindexIndex


class _Index:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def finish(self, row: Any) -> None:
        self.calls.append(f'finish {row.space_key}')

    async def count(self, *_a: Any) -> int:
        self.calls.append('count')
        return 0


class _Encoder:
    async def encode(self, *_a: Any) -> dict[int, list[float]]:
        msg = 'a relist encodes nothing'
        raise AssertionError(msg)


def _ctx() -> Any:
    @asynccontextmanager
    async def session() -> Any:
        yield object()

    params = EmbeddingReindexParams(
        space_key=KEY_CLIP, target=Target.FRAME, mode=ReindexMode.RELIST, batch_size=64
    )
    return SimpleNamespace(
        project_id=PROJECT,
        job_id=uuid.uuid4(),
        session=session,
        params=params.model_dump(mode='json'),
        resume_from=None,
    )


def _with_space(monkeypatch: pytest.MonkeyPatch, status: Status) -> list[str]:
    finished: list[str] = []

    async def get_space(*_a: Any, **_k: Any) -> Any:
        return space(Target.FRAME, KEY_CLIP, status=status)

    async def finish_run(_s: Any, _job: Any) -> None:
        finished.append('run finished')

    monkeypatch.setattr(reindex, '_space', get_space)
    monkeypatch.setattr(reindex.reindex_runs, 'finish_run', finish_run)
    return finished


@pytest.mark.asyncio
async def test_a_relist_rebuilds_the_index_of_a_ready_space_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    finished = _with_space(monkeypatch, Status.READY)
    index = _Index()

    result = await reindex.run_reindex(
        _ctx(), cast('ReindexIndex', index), cast('Encoder', _Encoder())
    )

    assert result == {'mode': 'relist', 'space_key': KEY_CLIP}
    assert index.calls == [f'finish {KEY_CLIP}']
    assert finished == ['run finished']


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [Status.BUILDING, Status.FAILED, Status.RETIRING])
async def test_a_relist_of_a_space_that_is_not_ready_is_refused(
    monkeypatch: pytest.MonkeyPatch, status: Status
) -> None:
    finished = _with_space(monkeypatch, status)
    index = _Index()

    with pytest.raises(EmbeddingSpaceError) as refused:
        await reindex.run_reindex(_ctx(), cast('ReindexIndex', index), cast('Encoder', _Encoder()))

    assert refused.value.code == 'embedding_space_state'
    assert index.calls == []
    assert finished == []
