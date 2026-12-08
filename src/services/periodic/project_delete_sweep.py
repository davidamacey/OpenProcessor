"""``op.periodic.project_delete_sweep``: finish every delete left ``deleting`` with no live finish.

A DELETE marks the project ``deleting`` and then starts the ``project_delete`` job in a second
transaction. A process that dies between the two, or a finish that failed (a model that would not
unload, a store that was down), leaves the row ``deleting`` and the slug reserved with nothing to
finish it. A running finish that loses its worker is the reaper's (lease, then ``auto_resume``);
this tick covers the rest: a project ``deleting`` for longer than :data:`GRACE_S` gets a new finish,
started as the system and forced: a person already confirmed the delete, so the finish never rolls it back for a slow job. A live finish answers ``job_busy`` and is left alone; the idempotency key
carries the time slot, so a message delivered twice starts one job and a finish that keeps
failing is tried once per slot.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import time

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.engine import get_sync_engine
from src.db.repos import projects as projects_repo
from src.db.session import sync_deployment_tx, system_actor
from src.services.periodic.runner import PeriodicTickError, TickReport, start_job_or_busy


logger = get_logger(__name__)

KIND = 'project_delete'
TASK = 'op.periodic.project_delete_sweep'
GRACE_S = 120
"""How long a ``deleting`` row is left to the route's own job start before the sweep acts."""
SLOT_S = 600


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


async def tick(now: float | None = None) -> TickReport:
    at = time.time() if now is None else now
    slot = int(at // SLOT_S)
    report = TickReport()
    slugs = await asyncio.to_thread(stale_deleting_slugs, dt.datetime.fromtimestamp(at, dt.UTC))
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
    if report.failed:
        raise PeriodicTickError(f'{TASK}: {report.failed}')
    return report
