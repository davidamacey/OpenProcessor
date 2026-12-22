"""What a copy into a project had begun when its job stopped for good.

A send or a combine names a page in its job's checkpoint before it places the page's files (and the
still phase before it lands a page), so a job that runs again settles that page first. A job that
failed or was canceled does not run again: its files and stills are settled here.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy.orm import Session

from src.core.logging import get_logger
from src.db.engine import get_sync_engine
from src.db.repos import combine_runs, jobs, projects as projects_repo
from src.db.session import async_session_factory, project_tx, sync_deployment_tx, system_actor
from src.services.erasure.redrive import ROW_ERRORS
from src.services.library.send_to_project import keep_of
from src.services.library.video.send_stills import settle_landing
from src.services.projects.combine import source_hold
from src.services.projects.records import record_from_row


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from src.config.projects import ProjectRecord
    from src.services.periodic.runner import TickReport
    from src.services.projects.combine.selection import KeepPhotos


logger = get_logger(__name__)

_ACTOR = 'periodic copy leftovers'
_PAGE = 100


@dataclass(frozen=True)
class DeadCopy:
    """One stopped copy job. A project that is gone or being deleted is ``None``."""

    job_id: uuid.UUID
    project_id: uuid.UUID
    """The job's own project: the library of a send, the target of a combine."""
    target: ProjectRecord | None
    """Gone: its files go with it, nothing to settle."""
    source_slug: str
    """Where the page in ``placing`` was copied from."""
    library: ProjectRecord | None
    keep: KeepPhotos | None
    """A send's rules, asked again for the stills it was landing."""
    checkpoint: Mapping[str, Any]
    busy: bool
    """Another copy into the target is live: it may be placing the very same files."""


def dead_copies(after: uuid.UUID | None) -> list[DeadCopy]:
    """The next stopped copy jobs after ``after`` with something begun (sync; call off the loop)."""
    with (
        system_actor(_ACTOR),
        Session(get_sync_engine()) as session,
        sync_deployment_tx(session, _ACTOR),
    ):
        rows = combine_runs.stopped_copies(session, after, _PAGE)
        if not rows:
            return []
        by_id = {
            r.id: record_from_row(r)
            for r in projects_repo.list_projects_sync(session)
            if r.status != 'deleting'
        }
        return [
            DeadCopy(
                job_id=row.job_id,
                project_id=row.project_id,
                target=by_id.get(row.target_project_id),
                source_slug=(row.checkpoint.get('placing') or {}).get('source', ''),
                library=by_id.get(row.project_id),
                keep=keep_of(row.params['send']) if 'send' in row.params else None,
                checkpoint=row.checkpoint,
                busy=row.busy,
            )
            for row in rows
        ]


async def _drop(dead: DeadCopy) -> None:
    async with async_session_factory()() as session, project_tx(session, dead.project_id):
        await session.run_sync(jobs.drop_begun_copy, dead.job_id)


async def _settle(dead: DeadCopy) -> None:
    placing = dead.checkpoint.get('placing')
    landing = (dead.checkpoint.get('stills') or {}).get('landing')
    if dead.target is not None:
        if placing:
            await source_hold.settle_placed(dead.target, dead.source_slug, placing['photos'])
        if landing and dead.library is not None:
            await settle_landing(dead.job_id, dead.library, dead.target, landing, dead.keep)
        elif (
            landing
        ):  # no library to name them from: what has no row still goes (row: photo, id, time, hash)
            await source_hold.settle_stills(dead.target, [row[3] for row in landing])
    await _drop(dead)


async def settle_dead_copies(report: TickReport) -> None:
    """Settle every stopped copy job; one that cannot be settled now keeps its record."""
    after = None
    while page := await asyncio.to_thread(dead_copies, after):
        for dead in page:
            name = str(dead.job_id)
            if dead.busy:
                report.skipped_busy.append(name)
                continue
            try:
                with system_actor(_ACTOR):
                    await _settle(dead)
            except ROW_ERRORS as exc:
                logger.warning('copy_leftovers_failed', job_id=name, exc_info=True)
                report.failed[name] = f'{type(exc).__name__}: {exc}'
                continue
            logger.info('copy_leftovers_settled', job_id=name)
            report.done.append(name)
        after = page[-1].job_id


__all__ = ['DeadCopy', 'dead_copies', 'settle_dead_copies']
