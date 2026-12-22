"""What a copy into a project had begun when its job stopped for good.

A send or a combine names a page in its job's checkpoint before it places the page's files (and the
still phase before it lands a page), so a job that runs again settles that page first. A job that
failed or was canceled does not run again: its files and stills are settled here.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.clients.photo_path_errors import PhotoPathCallError, PhotoPathUnavailableError
from src.core.logging import get_logger
from src.db.engine import get_sync_engine
from src.db.repos import combine_runs, jobs, projects as projects_repo
from src.db.session import async_session_factory, project_tx, sync_deployment_tx, system_actor
from src.services.library.video.send_stills import settle_landing
from src.services.projects.combine import source_hold
from src.services.projects.records import record_from_row


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from src.config.projects import ProjectRecord
    from src.services.periodic.runner import TickReport


logger = get_logger(__name__)

_ACTOR = 'periodic copy leftovers'
_BATCH = 100
"""Stopped jobs settled per tick; the rest wait for the next."""


@dataclass(frozen=True)
class DeadCopy:
    """One stopped copy job. A project that is gone or being deleted is ``None``: its files go with
    it."""

    job_id: uuid.UUID
    project_id: uuid.UUID
    """The job's own project: the library of a send, the target of a combine."""
    target: ProjectRecord | None
    source: ProjectRecord | None
    """Where the page in ``placing`` was copied from."""
    library: ProjectRecord | None
    checkpoint: Mapping[str, Any]
    busy: bool
    """Another copy into the target is live: it may be placing the very same files."""


def dead_copies() -> list[DeadCopy]:
    """The stopped copy jobs with something begun (sync; call off the loop)."""
    with (
        system_actor(_ACTOR),
        Session(get_sync_engine()) as session,
        sync_deployment_tx(session, _ACTOR),
    ):
        rows = combine_runs.stopped_copies(session, _BATCH)
        if not rows:
            return []
        records = [
            record_from_row(r)
            for r in projects_repo.list_projects_sync(session)
            if r.status != 'deleting'
        ]
        by_id = {r.id: r for r in records}
        by_slug = {r.slug: r for r in records}
        return [
            DeadCopy(
                job_id=row.job_id,
                project_id=row.project_id,
                target=by_id.get(row.target_project_id),
                source=by_slug.get((row.checkpoint.get('placing') or {}).get('source', '')),
                library=by_id.get(row.project_id),
                checkpoint=row.checkpoint,
                busy=combine_runs.has_live_build_job(
                    session, row.target_project_id, waiting_too=True
                ),
            )
            for row in rows
        ]


async def _drop(dead: DeadCopy) -> None:
    async with async_session_factory()() as session, project_tx(session, dead.project_id):
        await session.run_sync(jobs.drop_begun_copy, dead.job_id)


async def _settle(dead: DeadCopy) -> None:
    placing = dead.checkpoint.get('placing')
    if placing and dead.target is not None and dead.source is not None:
        await source_hold.settle_placed(dead.target, dead.source, placing['photos'])
    landing = (dead.checkpoint.get('stills') or {}).get('landing')
    if landing and dead.target is not None and dead.library is not None:
        await settle_landing(dead.job_id, dead.library, dead.target, landing)
    await _drop(dead)


async def settle_dead_copies(report: TickReport) -> None:
    """Settle every stopped copy job; one that cannot be settled now keeps its record."""
    for dead in await asyncio.to_thread(dead_copies):
        name = str(dead.job_id)
        if dead.busy:
            report.skipped_busy.append(name)
            continue
        try:
            with system_actor(_ACTOR):
                await _settle(dead)
        except (SQLAlchemyError, PhotoPathCallError, PhotoPathUnavailableError, OSError) as exc:
            logger.warning('copy_leftovers_failed', job_id=name, error=str(exc))
            report.failed[name] = f'{type(exc).__name__}: {exc}'
            continue
        logger.info('copy_leftovers_settled', job_id=name)
        report.done.append(name)


__all__ = ['DeadCopy', 'dead_copies', 'settle_dead_copies']
