"""Region text repository: reader runs.

Every function takes a session already inside ``project_tx`` and never commits. A vote over the
frames of one vehicle is stored as ``box_texts`` rows, not here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import func, update

from src.db.models.region_text import RegionTextRun


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession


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
