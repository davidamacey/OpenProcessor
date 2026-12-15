"""The worker that starts a build empties the space's table; the API never opens the vector role.

A switch back to a retired encoder revives its spaces in the API process, which holds no
``op_vector`` password. The table is made and emptied by the build job instead (the worker has the
role): a full build empties it once the row is ``building``, a backfill keeps what is there.
"""

from __future__ import annotations

import dataclasses
import uuid
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.domain.embedding_spaces import Status, Target
from src.services.embedding_spaces import reindex
from src.services.embedding_spaces.reindex import EmbeddingReindexParams, ReindexMode
from tests._fake_args import fake_job_context
from tests.embedding_spaces._reindex_fakes import FakeIndex
from tests.embedding_spaces._switch_world import KEY_CLIP, PROJECT, space


if TYPE_CHECKING:
    from src.services.embedding_spaces.reindex import ReindexIndex


class _Ctx:
    project_id = PROJECT
    job_id = uuid.uuid4()


class _Session:
    async def __aenter__(self) -> Any:
        return object()

    async def __aexit__(self, *_a: Any) -> None:
        return None


def _begin_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    async def begin_build(
        _session: Any, _project: Any, *, target: Target, key: str, prepare: Any, **_k: Any
    ) -> Any:
        row = dataclasses.replace(space(target, key), status=Status.BUILDING)
        await prepare(row)
        return row

    monkeypatch.setattr(reindex.spaces, 'begin_build', begin_build)
    monkeypatch.setattr(reindex, 'async_session_factory', lambda: _Session)


def _params(mode: ReindexMode) -> EmbeddingReindexParams:
    return EmbeddingReindexParams(space_key=KEY_CLIP, target=Target.ITEM, mode=mode)


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [Status.PENDING, Status.FAILED])
async def test_a_full_build_empties_the_table_after_it_is_made(
    monkeypatch: pytest.MonkeyPatch, status: Status
) -> None:
    _begin_calls(monkeypatch)
    index = FakeIndex(3)
    index.vectors[99] = [1.0]  # what a revived or half-filled table still holds
    row = dataclasses.replace(space(Target.ITEM, KEY_CLIP), status=status)
    await reindex._begin(
        fake_job_context(_Ctx()), _params(ReindexMode.BUILD), row, cast('ReindexIndex', index)
    )
    assert index.mapped == [row.vector_table]
    assert index.vectors == {}


@pytest.mark.asyncio
async def test_a_backfill_keeps_the_vectors_it_has(monkeypatch: pytest.MonkeyPatch) -> None:
    _begin_calls(monkeypatch)
    index = FakeIndex(3)
    index.vectors[1] = [1.0]
    row = dataclasses.replace(space(Target.ITEM, KEY_CLIP), status=Status.FAILED)
    await reindex._begin(
        fake_job_context(_Ctx()), _params(ReindexMode.BACKFILL), row, cast('ReindexIndex', index)
    )
    assert index.vectors == {1: [1.0]}
