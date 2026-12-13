"""The job ``outbound_sweep``: remove the burned copies nothing will serve again (plan 15 section 4.10).

Two passes, each a keyset walk in pages of :data:`~src.db.repos.outbound_copies.CHUNK`, **files before rows** (a
killed sweep leaves rows whose files are gone, which the next pass finds again; it never leaves a file with no row):

* the copies of a privacy revision older than the project's current one (Q15): an action changed since they were made,
  so their key is never asked for again;
* the copies not served for :data:`~src.domain.redaction.OUTBOUND_KEEP_UNUSED_DAYS` days, and the failed ones last
  tried more than :data:`~src.domain.redaction.FAILED_KEEP_DAYS` day ago (Q16).

It is started by the daily tick (:mod:`src.services.periodic.outbound_tick`) and when a privacy action changes
(:func:`src.services.curation.privacy_policy.change_policy`). A cancel stops between pages.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
from typing import TYPE_CHECKING, Any, Final

from src.clients.storage.roots import build_rooted_store
from src.config.project_context import current_project_key
from src.config.storage import storage_root_paths
from src.db.repos import outbound_copies as copies, privacy_policies
from src.domain.outbound_keys import copy_folder
from src.domain.redaction import FAILED_KEEP_DAYS, OUTBOUND_KEEP_UNUSED_DAYS
from src.services.jobs.bound import bound_job_project
from src.tasks.runtime.context import JobResult


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable

    from src.clients.storage.roots import RootedStore
    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)

JOB_KIND: Final = 'outbound_sweep'
Page = list[copies.SweepRow]


async def _remove(ctx: JobContext, project: uuid.UUID, store: RootedStore, page: Page) -> None:
    project_key = current_project_key()
    for row in page:
        await asyncio.to_thread(
            store.delete_prefix, copy_folder(project_key, row.image_id, row.copy_id)
        )
    async with ctx.session() as session:
        await copies.delete_copies(session, project, [r.copy_key for r in page])


async def _walk(
    ctx: JobContext,
    project: uuid.UUID,
    store: RootedStore,
    read: Callable[[Any, tuple[Any, int]], Awaitable[Page]],
    start: tuple[Any, int],
) -> int:
    """Remove every page ``read`` finds, from the cursor ``start``; the number of copies removed."""
    removed, cursor = 0, start
    while not ctx.cancelled():
        async with ctx.session() as session:
            page = await read(session, cursor)
        if not page:
            break
        await _remove(ctx, project, store, page)
        removed += len(page)
        cursor = (page[-1].cursor, page[-1].copy_key)
    return removed


async def run_sweep_job(ctx: JobContext) -> JobResult:
    """The handler of ``outbound_sweep``."""
    async with bound_job_project(ctx) as project:
        store = build_rooted_store(storage_root_paths())
        async with ctx.session() as session:
            row = await privacy_policies.read_policy(session, project)
        current = 0 if row is None else row.revision
        now = dt.datetime.now(dt.UTC)
        unused_before = now - dt.timedelta(days=OUTBOUND_KEEP_UNUSED_DAYS)
        failed_before = now - dt.timedelta(days=FAILED_KEEP_DAYS)
        old = await _walk(
            ctx,
            project,
            store,
            lambda s, c: copies.older_revision_page(s, project, current, after=c),
            (0, 0),
        )
        idle = await _walk(
            ctx,
            project,
            store,
            lambda s, c: copies.idle_page(
                s, project, unused_before=unused_before, failed_before=failed_before, after=c
            ),
            (copies.EPOCH, 0),
        )
    tally = {'older_revision': old, 'idle_or_failed': idle}
    logger.info('outbound_sweep job_id=%s %s', ctx.job_id, tally)
    return JobResult(tally)
