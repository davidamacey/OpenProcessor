"""Reads of a combine run's own rows: ``combine_runs`` and ``combine_sources`` beside the job.

Every function takes the caller's session inside the caller's transaction and never commits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import and_, bindparam, exists, func, literal_column, or_, select

from src.db.models.datasets import CombineRun, CombineSource
from src.db.models.jobs import Job
from src.domain import job_states


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.orm import Session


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


def has_live_build_job(session: Session, target_project_id: uuid.UUID) -> bool:
    """Whether a job that can still settle the ``building`` target is live: a combine into it, or
    the part of a send that claimed it (a later part only waits). The live statuses are named as
    literals, the predicates of ``ix_jobs_active`` and ``ix_jobs_interrupted``; the run is read by
    its key ``job_id``. Deployment scope: a send's job is the library's, its run the target's."""
    live = or_(
        Job.status.in_(
            bindparam('active', sorted(job_states.ACTIVE), expanding=True, literal_execute=True)
        ),
        and_(Job.status == literal_column(f"'{job_states.INTERRUPTED}'"), Job.auto_resume),
    )
    waits = func.coalesce(Job.params[('send', 'existing_target')].astext, 'false') == 'true'
    found = select(
        exists().where(
            CombineRun.job_id == Job.id,
            CombineRun.target_project_id == target_project_id,
            live,
            ~waits,
        )
    )
    return bool(session.execute(found).scalar_one())
