"""Region text repository: reader runs.

Every function takes a session already inside ``project_tx`` and never commits. A vote over the
frames of one vehicle is stored as ``box_texts`` rows, not here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import func, text, update

from src.db.models.region_text import RegionTextRun


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

RUN_TOTAL_CAP = 10_000
"""Runs counted for a list's total; above it the total is capped."""


async def open_run(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    trigger: str,
    reader: str,
    reader_version: str,
    created_by: str,
    profile: tuple[uuid.UUID, int] | None = None,
    job_id: uuid.UUID | None = None,
    params: Mapping[str, Any] | None = None,
) -> uuid.UUID:
    """Start a run. A second open ``region_pass`` for the same reader configuration raises
    ``IntegrityError`` (``uq_region_text_runs_open_pass``); the caller joins or waits."""
    run = RegionTextRun(
        project_id=project_id,
        job_id=job_id,
        trigger=trigger,
        reader=reader,
        reader_version=reader_version,
        profile_config_id=profile[0] if profile else None,
        profile_revision=profile[1] if profile else None,
        params=dict(params or {}),
        created_by=created_by,
    )
    session.add(run)
    await session.flush()
    return run.id


async def finish_run(
    session: AsyncSession, project_id: uuid.UUID, run_id: uuid.UUID, counts: Mapping[str, Any]
) -> bool:
    """Close an open run with its counts; ``False`` when it was already closed or is not this
    project's."""
    result = await session.execute(
        update(RegionTextRun)
        .where(
            RegionTextRun.id == run_id,
            RegionTextRun.project_id == project_id,
            RegionTextRun.finished_at.is_(None),
        )
        .values(counts=dict(counts), finished_at=func.now())
        .returning(RegionTextRun.id)
    )
    return result.scalar_one_or_none() is not None


RUNS_FIRST = text(
    'SELECT id, trigger, reader, reader_version, profile_config_id, profile_revision, job_id, '
    'started_at, finished_at, created_by, counts FROM region_text_runs WHERE project_id = :project '
    'ORDER BY started_at DESC, id DESC LIMIT :limit'
)
# row-comparison keyset kept: baselined in rls_leakproof.txt with its plan test; the range form (queries.keyset.range_after) changes the plan and needs a plan test against PostgreSQL first
RUNS_NEXT = text(
    'SELECT id, trigger, reader, reader_version, profile_config_id, profile_revision, job_id, '
    'started_at, finished_at, created_by, counts FROM region_text_runs WHERE project_id = :project '
    'AND (started_at, id) < (:after_at, :after_id) ORDER BY started_at DESC, id DESC LIMIT :limit'
)
RUNS_COUNT = text(
    'SELECT count(*) FROM (SELECT 1 FROM region_text_runs WHERE project_id = :project '
    'LIMIT :cap) AS bounded'
)


async def list_runs(
    session: AsyncSession,
    project_id: uuid.UUID,
    after: tuple[dt.datetime, uuid.UUID] | None,
    limit: int,
) -> Sequence[Any]:
    """The project's runs, newest first, ``limit`` of them after ``after`` (``started_at`` and id of
    the last one served), by ``ix_region_text_runs_project``; the id only orders runs that started
    in the same instant."""
    params: dict[str, Any] = {'project': project_id, 'limit': limit}
    if after is None:
        return (await session.execute(RUNS_FIRST, params)).all()
    params |= {'after_at': after[0], 'after_id': after[1]}
    return (await session.execute(RUNS_NEXT, params)).all()


async def count_runs(session: AsyncSession, project_id: uuid.UUID) -> tuple[int, bool]:
    """``(runs, capped)``: the project's runs up to :data:`RUN_TOTAL_CAP`, and whether there are
    more."""
    n = (
        await session.execute(RUNS_COUNT, {'project': project_id, 'cap': RUN_TOTAL_CAP + 1})
    ).scalar_one()
    return min(n, RUN_TOTAL_CAP), n > RUN_TOTAL_CAP
