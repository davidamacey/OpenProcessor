"""Reads of a combine run's own rows: ``combine_runs`` and ``combine_sources`` beside the job.

Every function takes the caller's session inside the caller's transaction and never commits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from src.db.models.datasets import CombineRun, CombineSource


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


async def class_mapping(session: AsyncSession, job_id: uuid.UUID) -> Any:
    """The previewed plan document of the job's run, ``None`` when it has no run."""
    return (
        await session.execute(select(CombineRun.class_mapping).where(CombineRun.job_id == job_id))
    ).scalar_one_or_none()


async def find_run(session: AsyncSession, job_id: uuid.UUID) -> CombineRun | None:
    return (
        await session.execute(select(CombineRun).where(CombineRun.job_id == job_id))
    ).scalar_one_or_none()


async def source_slugs(session: AsyncSession, job_id: uuid.UUID) -> list[str]:
    """The source slugs of the run in position order."""
    return list(
        (
            await session.execute(
                select(CombineSource.source_slug)
                .where(CombineSource.job_id == job_id)
                .order_by(CombineSource.position)
            )
        ).scalars()
    )
