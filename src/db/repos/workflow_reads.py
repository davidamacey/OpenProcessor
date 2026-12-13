"""The training and promotion facts the workflow checklist reads (inside the caller's ``project_tx``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import exists, func, select

from src.db.models.jobs import Job
from src.db.models.training import Promotion, TrainingRun
from src.domain import job_states as js


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


async def finished_run_classes(session: AsyncSession, project: uuid.UUID) -> list[list[str]]:
    """The class names of each finished run of the project, newest first."""
    stmt = (
        select(TrainingRun.class_names)
        .join(Job, Job.id == TrainingRun.job_id)
        .where(
            TrainingRun.project_id == project,
            Job.status.in_((js.COMPLETED, js.COMPLETED_WITH_ERRORS)),
        )
        .order_by(Job.created_at.desc(), Job.id.desc())
    )
    return [list(names) for names in (await session.execute(stmt)).scalars()]


async def count_training_runs(session: AsyncSession, project: uuid.UUID) -> int:
    stmt = select(func.count()).select_from(TrainingRun).where(TrainingRun.project_id == project)
    return int((await session.execute(stmt)).scalar_one())


async def has_live_promotion(session: AsyncSession, project: uuid.UUID) -> bool:
    query = select(Promotion.id).where(
        Promotion.project_id == project, Promotion.superseded_at.is_(None)
    )
    return bool((await session.execute(select(exists(query)))).scalar_one())
