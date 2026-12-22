"""``op.periodic.project_delete_sweep``: finish what a project's create or delete left behind.

A DELETE marks the project ``deleting`` and then starts the ``project_delete`` job in a second
transaction. A process that dies between the two, or a finish that failed (a model that would not
unload, a store that was down), leaves the row ``deleting`` and the slug reserved with nothing to
finish it. A running finish that loses its worker is the reaper's (lease, then ``auto_resume``);
this tick covers the rest: a project ``deleting`` for longer than :data:`GRACE_S` gets a new finish,
started as the system and forced: a person already confirmed the delete, so the finish never rolls it back for a slow job. A live finish answers ``job_busy`` and is left alone; the idempotency key
carries the time slot, so a message delivered twice starts one job and a finish that keeps
failing is tried once per slot.

A copy job that stopped for good leaves what it had begun to :mod:`src.services.periodic.copy_leftovers`.

A combine or a send to a new project claims the row ``building`` and its job settles it. A job that
ended before it ran (canceled while queued, waited too long) settles nothing, so a project
``building`` for longer than :data:`GRACE_S` with no such job live is settled ``failed``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import time
from typing import TYPE_CHECKING

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.engine import get_sync_engine
from src.db.repos import combine_runs, projects as projects_repo
from src.db.session import sync_deployment_tx, system_actor
from src.services.periodic import copy_leftovers
from src.services.periodic.runner import PeriodicTickError, TickReport, start_job_or_busy
from src.services.projects import lifecycle
from src.services.projects.combine.target import SEND_ORIGIN
from src.services.projects.records import record_from_row


if TYPE_CHECKING:
    from src.config.projects import ProjectRecord


logger = get_logger(__name__)

KIND = 'project_delete'
TASK = 'op.periodic.project_delete_sweep'
GRACE_S = 120
"""How long a ``deleting`` row is left to the route's own job start before the sweep acts."""
SLOT_S = 600
_COPY_ORIGINS = (SEND_ORIGIN, 'combine')
"""``origin.kind`` of a ``building`` row whose copy job settles it."""


def stale_deleting_slugs(now: dt.datetime) -> list[str]:
    """The slugs ``deleting`` since before ``now - GRACE_S``, sorted (sync; call off the loop)."""
    cutoff = now - dt.timedelta(seconds=GRACE_S)
    with (
        system_actor('project delete sweep'),
        Session(get_sync_engine()) as session,
        sync_deployment_tx(session, 'project delete sweep'),
    ):
        rows = projects_repo.list_projects_sync(session)
    return [r.slug for r in rows if r.status == 'deleting' and r.updated_at < cutoff]


def abandoned_builds(now: dt.datetime) -> list[ProjectRecord]:
    """The projects ``building`` since before ``now - GRACE_S`` for a copy whose job is over (sync;
    call off the loop)."""
    cutoff = now - dt.timedelta(seconds=GRACE_S)
    with (
        system_actor('project build sweep'),
        Session(get_sync_engine()) as session,
        sync_deployment_tx(session, 'project build sweep'),
    ):
        return [
            record_from_row(r)
            for r in projects_repo.list_projects_sync(session)
            if r.status == 'building'
            and (r.origin or {}).get('kind') in _COPY_ORIGINS
            and r.updated_at < cutoff
            and not combine_runs.has_live_build_job(session, r.id)
        ]


async def _settle_abandoned(at: dt.datetime, report: TickReport) -> None:
    for record in await asyncio.to_thread(abandoned_builds, at):
        try:
            with system_actor(f'periodic {TASK}'):
                await lifecycle.finish_building(record, ok=False)
        except (SQLAlchemyError, RequestRejectedError, OSError) as exc:
            logger.warning('project_build_sweep_failed', project=record.slug, error=str(exc))
            report.failed[record.slug] = f'{type(exc).__name__}: {exc}'
            continue
        logger.warning('project_build_abandoned', project=record.slug)
        report.done.append(record.slug)


async def tick(now: float | None = None) -> TickReport:
    at = time.time() if now is None else now
    slot = int(at // SLOT_S)
    report = TickReport()
    moment = dt.datetime.fromtimestamp(at, dt.UTC)
    await _settle_abandoned(moment, report)
    slugs = await asyncio.to_thread(stale_deleting_slugs, moment)
    for slug in slugs:
        try:
            with system_actor(f'periodic {TASK}'):
                started = await start_job_or_busy(
                    None, KIND, f'{KIND}_sweep:{slug}:{slot}', params={'slug': slug, 'force': True}
                )
        except (SQLAlchemyError, RequestRejectedError, OSError) as exc:
            logger.warning('project_delete_sweep_failed', project=slug, error=str(exc))
            report.failed[slug] = f'{type(exc).__name__}: {exc}'
            continue
        if started:
            logger.warning('project_delete_resumed', project=slug)
            report.done.append(slug)
        else:
            report.skipped_busy.append(slug)
    await copy_leftovers.settle_dead_copies(report)  # last: it never holds back the deletes
    if report.failed:
        raise PeriodicTickError(f'{TASK}: {report.failed}')
    return report
