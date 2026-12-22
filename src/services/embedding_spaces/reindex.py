"""The re-index job's logic: time-sliced, resumable, no finished document encoded twice.

Embeddings plan 5.5. The handler in ``src/tasks/embedding_reindex.py`` binds this to the job
runtime; everything outside the process (the vector tables, the encoder) is a port, so the logic
runs against fakes and the real adapters are swapped in by the worker image.

One batch is: read a page of subjects (their keys) after the cursor, encode them, write the vectors
with a guard on the revision read, count, record progress, then write the fenced checkpoint. The
checkpoint is the only thing a redelivery trusts, so a batch is repeated at most once and the
writes are idempotent (the same vector replaces the same row).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from src.db.repos import embedding_reindex_runs as reindex_runs, embedding_spaces as repo
from src.db.session import async_session_factory
from src.domain.embedding_spaces import EmbeddingSpaceError, Status, Target
from src.services.embedding_spaces import spaces
from src.services.jobs.bound import bound_job_project
from src.services.models.model_wait import ModelWaitCancelledError, retry_while_models_load
from src.services.vector_index.build import VectorIndexError
from src.tasks.runtime.context import JobResult, Paused, Yield


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.domain.content_ref import PhotoFile
    from src.tasks.runtime.context import JobContext

VERIFY_SAMPLE = 200
VERIFY_MIN_COSINE = 0.999
STATE_DEFERRED = 'deferred'
STATE_FAILED = 'failed'
Outcome = Literal['written', 'moved', 'missing']


class ReindexMode(StrEnum):
    BUILD = 'build'
    BACKFILL = 'backfill'
    CLEAR = 'clear'
    #: Rebuild only the index of a ready space, its lists sized for the rows it holds now (a space that
    #: outgrew its lists, ``src.domain.vector_index.needs_new_lists``); nothing is encoded or written.
    RELIST = 'relist'


class EmbeddingReindexParams(BaseModel):
    """The job's ``params`` (the exclusive scope is ``<target>:<space_key>``: a MobileCLIP library's
    frame, item and box spaces share one key)."""

    model_config = ConfigDict(extra='forbid')

    space_key: str
    target: Target
    mode: ReindexMode = ReindexMode.BUILD
    batch_size: int = Field(default=64, ge=1, le=512)
    scope: dict[str, Any] | None = None
    switch: bool = Field(
        default=False,
        description="The build is one of a library's encoder switch: when the last is ready, the new spaces become primary.",
    )


class ReindexVerifyError(Exception):
    """The finished build did not pass the verify step; the space is marked ``failed``."""


@dataclass(frozen=True)
class DocRef:
    """A subject to embed: its key (``item_key``, ``box_key`` or ``photo_key``), the box read with
    it (``None`` for a frame), the revision the page read and the photo the engine reads (``None``
    for a photo whose content is not hashed yet: it cannot be embedded)."""

    key: int
    bbox_norm: tuple[float, ...] | None = None
    input_rev: int = 0
    photo: PhotoFile | None = None


@dataclass(frozen=True)
class VectorWrite:
    """``input_rev`` is what the page read; the write is skipped if the subject moved since."""

    key: int
    vector: Sequence[float]
    input_rev: int = 0


class ReindexIndex(Protocol):
    """The vector tables and the record: keyset pages over the subject keys, guarded writes."""

    async def prepare(self, space: repo.SpaceRow) -> None:
        """Make what the run writes into (idempotent)."""
        ...

    async def count(self, space: repo.SpaceRow, mode: ReindexMode, scope: Mapping[str, Any]) -> int:
        """Documents the run will visit."""
        ...

    async def page(
        self,
        space: repo.SpaceRow,
        mode: ReindexMode,
        scope: Mapping[str, Any],
        after: int | None,
        size: int,
    ) -> list[DocRef]:
        """Up to ``size`` subjects with a key greater than ``after`` (a redelivery resumes by key)."""
        ...

    async def write(
        self, space: repo.SpaceRow, writes: Sequence[VectorWrite]
    ) -> dict[int, Outcome]: ...

    async def mark(self, space: repo.SpaceRow, keys: Sequence[int], state: str) -> None: ...

    async def count_with_vector(self, space: repo.SpaceRow) -> int: ...

    async def sample(self, space: repo.SpaceRow, size: int) -> list[DocRef]:
        """Random subjects that hold a vector in this space."""
        ...

    async def read_vectors(
        self, space: repo.SpaceRow, keys: Sequence[int]
    ) -> dict[int, Sequence[float]]: ...

    async def finish(self, space: repo.SpaceRow) -> None:
        """After the fill: build the space's approximate index and refuse a table whose index is
        not valid, so a space is never ``ready`` without it."""
        ...

    async def clear(self, space: repo.SpaceRow) -> None: ...


class Encoder(Protocol):
    """Decode each image once and encode the batch on the frame engine; a document that cannot be decoded
    or encoded is absent from the answer."""

    async def encode(
        self, space: repo.SpaceRow, docs: Sequence[DocRef]
    ) -> dict[int, Sequence[float]]: ...


@dataclass
class Cursor:
    after: int | None = None
    done: int = 0
    failed: int = 0
    skipped: int = 0
    total: int | None = None

    @classmethod
    def load(cls, saved: Any) -> Cursor:
        if not isinstance(saved, dict):
            return cls()
        return cls(
            after=None if saved.get('after') is None else int(saved['after']),
            done=int(saved.get('done', 0)),
            failed=int(saved.get('failed', 0)),
            skipped=int(saved.get('skipped', 0)),
            total=saved.get('total'),
        )

    def dump(self) -> dict[str, Any]:
        return {
            'after': self.after,
            'done': self.done,
            'failed': self.failed,
            'skipped': self.skipped,
            'total': self.total,
        }

    def counters(self) -> dict[str, int]:
        return {'failed': self.failed, 'skipped': self.skipped}


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


async def _space(ctx: JobContext, params: EmbeddingReindexParams) -> repo.SpaceRow:
    assert ctx.project_id is not None
    async with ctx.session() as session:
        row = await repo.get_space(session, ctx.project_id, params.target, params.space_key)
    if row is None:
        raise EmbeddingSpaceError(
            'embedding_space_not_found',
            f'no {params.target.value} space {params.space_key}',
            status=404,
        )
    return row


async def _begin(
    ctx: JobContext, params: EmbeddingReindexParams, row: repo.SpaceRow, index: ReindexIndex
) -> repo.SpaceRow:
    """``pending``/``failed`` -> ``building``; a ``building`` space is a redelivery or a restart,
    and a ``ready`` one is only valid for a ``backfill``.

    A full build starts from an empty table (a revived space or a half-filled one may hold rows of
    a past fill): the worker, which holds the vector role, makes the table and empties it here, so
    the API never opens that role."""
    assert ctx.project_id is not None
    if row.status in (Status.PENDING, Status.FAILED):

        async def prepare(moved: repo.SpaceRow) -> None:
            await index.prepare(moved)
            if params.mode is ReindexMode.BUILD:
                await index.clear(moved)

        async with async_session_factory()() as session:
            return await spaces.begin_build(
                session,
                ctx.project_id,
                target=params.target,
                key=params.space_key,
                prepare=prepare,
                job_id=ctx.job_id,
            )
    if row.status is Status.BUILDING or (
        row.status is Status.READY and params.mode is ReindexMode.BACKFILL
    ):
        return row
    raise EmbeddingSpaceError(
        'embedding_space_state', f'{row.space_key} is {row.status.value}; cannot re-index'
    )


async def _record(ctx: JobContext, cursor: Cursor) -> None:
    await _record_counts(ctx, cursor)
    await ctx.progress(cursor.done, cursor.total, 'encode', cursor.counters())
    await ctx.checkpoint(cursor.dump())


async def _record_counts(ctx: JobContext, cursor: Cursor) -> None:
    """The run's counts as they stand (absolute, so a repeat writes the same numbers). Also called
    when the fill ends: a run over no subjects records no batch, and the switch reads these counts
    to know the build is complete."""
    async with ctx.session() as session:
        await reindex_runs.record_counts(
            session,
            ctx.job_id,
            total=cursor.total,
            done=cursor.done,
            failed=cursor.failed,
            skipped=cursor.skipped,
        )


async def _batch(
    space: repo.SpaceRow,
    docs: Sequence[DocRef],
    index: ReindexIndex,
    encoder: Encoder,
    cursor: Cursor,
) -> None:
    vectors = await encoder.encode(space, docs)
    writes = [VectorWrite(d.key, vectors[d.key], d.input_rev) for d in docs if d.key in vectors]
    outcomes = await index.write(space, writes) if writes else {}
    deferred = [i for i, o in outcomes.items() if o == 'moved']
    failed = [d.key for d in docs if d.key not in vectors]
    if deferred:
        await index.mark(space, deferred, STATE_DEFERRED)
    if failed:
        await index.mark(space, failed, STATE_FAILED)
    cursor.done += sum(1 for o in outcomes.values() if o == 'written')
    cursor.skipped += len(deferred) + sum(1 for o in outcomes.values() if o == 'missing')
    cursor.failed += len(failed)
    cursor.after = docs[-1].key


async def _verify(
    ctx: JobContext,
    space: repo.SpaceRow,
    index: ReindexIndex,
    encoder: Encoder,
    cursor: Cursor,
) -> None:
    await ctx.progress(cursor.done, cursor.total, 'verify', cursor.counters(), force=True)
    held = await index.count_with_vector(space)
    if held < cursor.done:
        raise ReindexVerifyError(f'{held} documents hold a vector, {cursor.done} were written')
    sample = await index.sample(space, VERIFY_SAMPLE)
    if not sample:
        return
    fresh = await encoder.encode(space, sample)
    stored = await index.read_vectors(space, [d.key for d in sample])
    for doc in sample:
        if doc.key not in fresh or doc.key not in stored:
            raise ReindexVerifyError(f'{doc.key} cannot be compared')
        if cosine(fresh[doc.key], stored[doc.key]) < VERIFY_MIN_COSINE:
            raise ReindexVerifyError(f'{doc.key} re-encodes below cosine {VERIFY_MIN_COSINE}')


async def _clear(ctx: JobContext, params: EmbeddingReindexParams, index: ReindexIndex) -> Any:
    assert ctx.project_id is not None
    row = await _space(ctx, params)
    if row.status not in (Status.RETIRING, Status.FAILED):
        raise EmbeddingSpaceError(
            'embedding_space_state',
            f'{row.space_key} is {row.status.value}; retire or abandon it first',
        )
    await index.clear(row)
    if row.status is Status.RETIRING:
        async with async_session_factory()() as session:
            await spaces.finish_retire(
                session, ctx.project_id, target=params.target, key=row.space_key
            )
    async with ctx.session() as session:
        await reindex_runs.finish_run(session, ctx.job_id)
    return {'mode': 'clear', 'space_key': row.space_key}


async def _relist(ctx: JobContext, params: EmbeddingReindexParams, index: ReindexIndex) -> Any:
    """Build or rebuild the index of a ready space for its current rows (the swap keeps an index in place)."""
    row = await _space(ctx, params)
    if row.status is not Status.READY:
        raise EmbeddingSpaceError(
            'embedding_space_state',
            f'{row.space_key} is {row.status.value}; only a ready space is resized',
        )
    await index.finish(row)
    async with ctx.session() as session:
        await reindex_runs.finish_run(session, ctx.job_id)
    return {'mode': 'relist', 'space_key': row.space_key}


async def _clear_if_abandoned(
    ctx: JobContext, params: EmbeddingReindexParams, index: ReindexIndex
) -> None:
    """A cancel with ``abandon`` marked the space ``failed`` first: empty its partial field now.

    The clear cannot be its own job while this one still holds the space's exclusive scope.
    """
    row = await _space(ctx, params)
    if row.status is Status.FAILED:
        await index.clear(row)


async def run_reindex(ctx: JobContext, index: ReindexIndex, encoder: Encoder) -> Any:
    """One delivery of the job: returns a result, :class:`Yield` at the slice, or :class:`Paused`.

    Cancel returns ``None`` at a batch boundary; the cancelled state is the wrapper's, and the
    space stays ``building`` with its partial field (re-startable as ``backfill``).
    """
    assert ctx.project_id is not None
    params = EmbeddingReindexParams.model_validate(dict(ctx.params))
    if params.mode is ReindexMode.CLEAR:
        return await _clear(ctx, params, index)
    if params.mode is ReindexMode.RELIST:
        return await _relist(ctx, params, index)
    space = await _begin(ctx, params, await _space(ctx, params), index)
    scope = params.scope or {}
    cursor = Cursor.load(ctx.resume_from)
    if cursor.total is None:
        cursor.total = await index.count(space, params.mode, scope)
    while True:
        if ctx.cancelled():
            await _clear_if_abandoned(ctx, params, index)
            return None
        if ctx.paused():
            return Paused()
        docs = await index.page(space, params.mode, scope, cursor.after, params.batch_size)
        if not docs:
            break
        try:
            await retry_while_models_load(
                partial(_batch, space, docs, index, encoder, cursor),
                ctx,
                done=cursor.done,
                total=cursor.total,
            )
        except ModelWaitCancelledError:
            await _clear_if_abandoned(ctx, params, index)
            return None
        await _record(ctx, cursor)
        if ctx.slice_due():
            return Yield()
    await _finish(ctx, params, space, index, encoder, cursor)
    return JobResult(
        {'done': cursor.done, 'failed': cursor.failed, 'skipped': cursor.skipped},
        with_errors=cursor.failed > 0,
    )


async def _finish(
    ctx: JobContext,
    params: EmbeddingReindexParams,
    space: repo.SpaceRow,
    index: ReindexIndex,
    encoder: Encoder,
    cursor: Cursor,
) -> None:
    assert ctx.project_id is not None
    await _record_counts(ctx, cursor)
    try:
        await _verify(ctx, space, index, encoder, cursor)
        await index.finish(space)
    except (ReindexVerifyError, VectorIndexError):
        async with async_session_factory()() as session:
            await spaces.mark_failed(
                session, ctx.project_id, target=params.target, key=space.space_key
            )
        raise
    if space.status is Status.BUILDING:
        async with async_session_factory()() as session:
            await spaces.mark_ready(
                session, ctx.project_id, target=params.target, key=space.space_key
            )
    async with ctx.session() as session:
        await reindex_runs.finish_run(session, ctx.job_id)
    if params.switch:
        # imported here: switch.py starts these jobs, so it imports this module
        from src.services.embedding_spaces.switch import promote_when_built

        # the flip queues the library's dependents (the meanings build reads the bound project's
        # document); the job itself binds no project, so the promote binds it
        async with bound_job_project(ctx):
            await promote_when_built(ctx.project_id)


__all__ = [
    'DocRef',
    'EmbeddingReindexParams',
    'Encoder',
    'ReindexIndex',
    'ReindexMode',
    'ReindexVerifyError',
    'VectorWrite',
    'run_reindex',
]
