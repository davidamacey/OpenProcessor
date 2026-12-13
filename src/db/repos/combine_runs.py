"""Reads of a combine run's own rows: ``combine_runs`` and ``combine_sources`` beside the job.

Every function takes the caller's session inside the caller's transaction and never commits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from src.db.models.datasets import CombineRun


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


async def class_mapping(session: AsyncSession, job_id: uuid.UUID) -> Any:
    """The previewed plan document of the job's run, ``None`` when it has no run."""
    return (
        await session.execute(select(CombineRun.class_mapping).where(CombineRun.job_id == job_id))
    ).scalar_one_or_none()
