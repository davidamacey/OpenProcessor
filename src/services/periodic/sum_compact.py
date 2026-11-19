"""The summary compactor job, its beat tick and the nightly drift check (15b sections 6.5 and 6.6).

``sum_compact`` is one job per project (``exclusive_group``, so no file or in-process lock): it compacts
in batches (:func:`src.db.repos.sum_compact.compact_batch`, one transaction each) and exits when a pass
has found no delta rows for :data:`IDLE_EXIT_S`, so a quiet project holds no worker; the next beat
tick starts it again when deltas are pending. Under load it runs until :data:`MAX_RUN_S`, below the
kind's soft limit, and the next tick restarts it. A batch that moved fewer rows than a full batch is
followed by a short pause (round 3, M3: a 0.2 s beat kept 30 writers' p99 within 0.4 % of no compactor).

The drift check is the rebuild of ``rebuild_tallies``: it inserts correcting deltas, which the next
compaction folds in. It is a beat tick of its own, not a job, with the long limits of ``db_backup``:
at 10 million items it took about 140 s per project (round 3, M4).
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy.exc import DBAPIError
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt

from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.repos import sum_compact as repo
from src.db.session import async_session_factory, project_tx
from src.services.jobs.service import start_job
from src.services.periodic.runner import PeriodicTickError, TickReport, read_tick_projects


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable

    from src.services.periodic.runner import TickProject
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

IDLE_EXIT_S: Final = 5.0
"""A pass that finds no delta for this long ends the job."""
MAX_RUN_S: Final = 240.0
"""The longest one job runs: under its 5 minute soft limit; the next tick starts another."""
PASS_PAUSE_S: Final = 0.2
"""The pause after a batch that was not full (the beat of round 3, M3)."""
DEADLOCK_ATTEMPTS: Final = 3
TICK_SLOT_S: Final = 5
REQUESTER: Final = 'beat'
_DEADLOCK: Final = '40P01'


def _deadlocked(exc: BaseException) -> bool:
    return isinstance(exc, DBAPIError) and getattr(exc.orig, 'sqlstate', None) == _DEADLOCK


async def _batch(ctx: JobContext, project: uuid.UUID) -> int:
    """One compactor transaction; two compactors that meet (a lapsed lease) may deadlock on a base
    row, and that is retried whole (15b section 6.5)."""
    async for attempt in AsyncRetrying(
        retry=retry_if_exception(_deadlocked),
        stop=stop_after_attempt(DEADLOCK_ATTEMPTS),
        reraise=True,
    ):
        with attempt:
            async with ctx.session() as session:
                return await repo.compact_batch(session, project)
    raise AssertionError('unreachable')  # pragma: no cover  AsyncRetrying always yields


async def run(ctx: JobContext) -> dict[str, Any]:
    """The body of job kind ``sum_compact``."""
    project = ctx.project_id
    if project is None:
        raise ValueError('sum_compact runs for one project')
    started = time.monotonic()
    quiet_since: float | None = None
    moved = batches = 0
    while not ctx.cancelled() and time.monotonic() - started < MAX_RUN_S:
        count = await _batch(ctx, project)
        now = time.monotonic()
        if count:
            moved += count
            batches += 1
            quiet_since = None
            await ctx.progress(moved, None, 'compacting', {'batches': batches})
        elif quiet_since is None:
            quiet_since = now
        elif now - quiet_since >= IDLE_EXIT_S:
            break
        if count < repo.BATCH:
            await asyncio.sleep(PASS_PAUSE_S)
    return {'moved': moved, 'batches': batches}


async def _start(project: uuid.UUID, key: str) -> bool:
    """Start ``sum_compact``; ``False`` when a job of its group is already live."""
    async with async_session_factory()() as session:
        try:
            await start_job(
                session, 'sum_compact', project, requested_by=REQUESTER, idempotency_key=key
            )
        except RequestRejectedError as exc:
            if isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy':
                return False
            raise
    return True


async def _each_project(
    body: Callable[[TickProject], Awaitable[object]], *, task: str
) -> TickReport:
    """``body`` for every tickable project; one project's failure does not stop the others."""
    report = TickReport()
    for project in await asyncio.to_thread(read_tick_projects):
        try:
            await body(project)
            report.done.append(project.slug)
        except (DBAPIError, RequestRejectedError, OSError) as exc:
            logger.warning(
                'periodic_project_failed', task=task, project=project.slug, error=str(exc)
            )
            report.failed[project.slug] = f'{type(exc).__name__}: {exc}'
    if report.failed:
        raise PeriodicTickError(f'{task}: {report.failed}')
    return report


async def compact_tick(*, now: float | None = None) -> TickReport:
    """Start the compactor of each project that has pending deltas."""
    slot = int((now if now is not None else time.time()) // TICK_SLOT_S)

    async def one(project: TickProject) -> None:
        async with async_session_factory()() as session, project_tx(session, project.id):
            pending = await repo.has_pending(session, project.id)
        if pending:
            await _start(project.id, f'sum_compact:{project.id}:{slot}')

    return await _each_project(one, task='op.periodic.sum_compact')


async def drift_tick() -> TickReport:
    """Recount every summary of each project and insert the corrections; log any (an alert)."""

    async def one(project: TickProject) -> None:
        async with async_session_factory()() as session, project_tx(session, project.id):
            corrected = await repo.rebuild_tallies(session, project.id)
        keys = {kind: n for kind, n in corrected.items() if n}
        if keys:
            logger.warning('summary_drift_corrected', project=project.slug, keys_by_kind=keys)

    return await _each_project(one, task='op.periodic.sum_drift_check')
