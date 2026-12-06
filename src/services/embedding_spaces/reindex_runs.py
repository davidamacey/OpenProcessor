"""The ``embedding_reindex_runs`` row of one re-index job: created with the job, counted by it."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import func, select, true, update
from sqlalchemy.dialects.postgresql import distinct_on

from src.db.models.embeddings import EmbeddingReindexRun, EmbeddingSpace
from src.db.models.jobs import Job


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession


async def create_run(
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    space_id: uuid.UUID,
    job_id: uuid.UUID,
    mode: str,
    scope: Mapping[str, Any] | None = None,
    bytes_estimate: int | None = None,
) -> uuid.UUID:
    """Insert the run inside the job's start transaction (``start_job(with_rows=...)``)."""
    run = EmbeddingReindexRun(
        project_id=project_id,
        space_id=space_id,
        job_id=job_id,
        mode=mode,
        scope=dict(scope or {}),
        bytes_estimate=bytes_estimate,
    )
    session.add(run)
    await session.flush()
    return run.id


async def record_counts(
    session: AsyncSession,
    job_id: uuid.UUID,
    *,
    total: int | None,
    done: int,
    failed: int,
    skipped: int,
) -> None:
    """Idempotent: the counts are absolute, so a redelivered batch writes the same numbers."""
    started = dt.datetime.now(dt.UTC)
    await session.execute(
        update(EmbeddingReindexRun)
        .where(EmbeddingReindexRun.job_id == job_id)
        .values(
            docs_total=total,
            docs_done=done,
            docs_failed=failed,
            docs_skipped=skipped,
            started_at=func.coalesce(EmbeddingReindexRun.started_at, started),
        )
    )


async def finish_run(session: AsyncSession, job_id: uuid.UUID) -> None:
    await session.execute(
        update(EmbeddingReindexRun)
        .where(EmbeddingReindexRun.job_id == job_id)
        .values(finished_at=dt.datetime.now(dt.UTC))
    )


@dataclass(frozen=True)
class LatestRun:
    """The newest run of a space with its job's status."""

    run_id: uuid.UUID
    mode: str
    job_status: str | None


async def latest_runs_by_space(
    session: AsyncSession, space_ids: Sequence[uuid.UUID]
) -> dict[uuid.UUID, LatestRun]:
    """The newest run of each space that has one (run ids are UUIDv7, so time ordered)."""
    if not space_ids:
        return {}
    rows = await session.execute(
        select(
            EmbeddingReindexRun.space_id,
            EmbeddingReindexRun.id,
            EmbeddingReindexRun.mode,
            Job.status,
        )
        .ext(distinct_on(EmbeddingReindexRun.space_id))
        .join(Job, Job.id == EmbeddingReindexRun.job_id)
        .where(EmbeddingReindexRun.space_id.in_(space_ids))
        .order_by(EmbeddingReindexRun.space_id, EmbeddingReindexRun.id.desc())
    )
    return {space: LatestRun(run, mode, status) for space, run, mode, status in rows}


def relist_outcomes_statement(space_ids: Sequence[uuid.UUID], per_space: int) -> Select[Any]:
    """The read of :func:`relist_outcomes` (its own function so a plan test explains the statement the service sends).

    One lateral read per asked space: that space's runs by ``ix_embedding_reindex_runs_space_id``, each run's job by
    its primary key, the newest ``per_space`` kept. A join of all the runs of the spaces to all the jobs lets the
    planner read the whole ``jobs`` table once the runs outnumber what a probe per run is worth.
    """
    newest = (
        select(
            EmbeddingReindexRun.id.label('run_id'),
            Job.status.label('status'),
            Job.finished_at.label('finished_at'),
        )
        .join(Job, Job.id == EmbeddingReindexRun.job_id)
        .where(
            EmbeddingReindexRun.space_id == EmbeddingSpace.id,
            EmbeddingReindexRun.mode == 'relist',
            Job.finished_at.is_not(None),
        )
        .order_by(EmbeddingReindexRun.id.desc())
        .limit(per_space)
        .lateral('newest')
    )
    return (
        select(EmbeddingSpace.id.label('space_id'), newest.c.status, newest.c.finished_at)
        .select_from(EmbeddingSpace)
        .join(newest, true())
        .where(EmbeddingSpace.id.in_(space_ids))
        .order_by(EmbeddingSpace.id, newest.c.run_id.desc())
    )


async def relist_outcomes(
    session: AsyncSession, space_ids: Sequence[uuid.UUID], *, per_space: int
) -> dict[uuid.UUID, list[tuple[bool, float]]]:
    """The newest ``per_space`` finished ``relist`` runs of each space, newest first, as (job failed, finished-at
    epoch seconds); a space with none is left out. One read for all the spaces."""
    if not space_ids:
        return {}
    rows = await session.execute(relist_outcomes_statement(space_ids, per_space))
    found: dict[uuid.UUID, list[tuple[bool, float]]] = {}
    for space, status, finished in rows:
        found.setdefault(space, []).append((status == 'failed', finished.timestamp()))
    return found


@dataclass(frozen=True)
class RunRef:
    job_id: uuid.UUID
    space_id: uuid.UUID
    space_key: str
    target: str
    mode: str


async def get_run_ref(session: AsyncSession, run_id: uuid.UUID) -> RunRef | None:
    found = (
        await session.execute(
            select(
                EmbeddingReindexRun.job_id,
                EmbeddingSpace.id,
                EmbeddingSpace.space_key,
                EmbeddingSpace.target,
                EmbeddingReindexRun.mode,
            )
            .join(EmbeddingSpace, EmbeddingSpace.id == EmbeddingReindexRun.space_id)
            .where(EmbeddingReindexRun.id == run_id)
        )
    ).one_or_none()
    return None if found is None else RunRef(*found)


async def get_run_view(session: AsyncSession, run_id: uuid.UUID) -> dict[str, Any] | None:
    """The run with its space key and its job's status and progress (row security scopes it)."""
    found = (
        await session.execute(
            select(EmbeddingReindexRun, EmbeddingSpace.space_key, Job.status, Job.progress)
            .join(EmbeddingSpace, EmbeddingSpace.id == EmbeddingReindexRun.space_id)
            .join(Job, Job.id == EmbeddingReindexRun.job_id)
            .where(EmbeddingReindexRun.id == run_id)
        )
    ).one_or_none()
    if found is None:
        return None
    run, key, status, progress = found
    return {
        'id': str(run.id),
        'space_key': key,
        'mode': run.mode,
        'scope': run.scope,
        'docs_total': run.docs_total,
        'docs_done': run.docs_done,
        'docs_failed': run.docs_failed,
        'docs_skipped': run.docs_skipped,
        'bytes_estimate': run.bytes_estimate,
        'started_at': run.started_at,
        'finished_at': run.finished_at,
        'job_id': str(run.job_id),
        'job_status': status,
        'job_progress': progress or {},
    }
