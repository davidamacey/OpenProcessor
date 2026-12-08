"""The sync of a calendar link (``ics_url`` account), the ICS branch of the job ``library_calendar_sync``.

The sealed address is opened in a thread, the calendar fetched with the guard of ``ics_fetch`` (no network
call under a database transaction), and, when the answer is new (``ETag`` or ``Last-Modified``, kept in the
calendar's ``sync_token``; ``304`` ends the pass), parsed in a thread and written in one guarded transaction:
the entries of the window upserted and the ones the file no longer lists deleted. A failure sets
``last_error`` to a word (never the address) and the next tick tries again.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from src.core.logging import get_logger
from src.db.repos import library_calendar as repo, library_calendar_ics as ics_repo
from src.services.library.calendar import ics, ics_fetch, matching, secrets as calendar_secrets
from src.services.library.calendar.sync_common import writing
from src.tasks.runtime.context import JobResult


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from src.services.library.calendar.sync_common import Plan
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)


async def _failed(
    ctx: JobContext, project: uuid.UUID, target: repo.SyncTarget, code: str
) -> JobResult:
    async with writing(ctx, project, target.account_key) as session:
        await repo.finish_account(session, project, target.account_key, code)
    logger.warning('calendar_link_failed', reason=code)
    return JobResult({'status': 'failed', 'reason': code}, with_errors=True)


async def run(
    ctx: JobContext,
    project: uuid.UUID,
    target: repo.SyncTarget,
    sources: Sequence[repo.SourceRow],
    plan: Plan,
) -> dict[str, Any] | JobResult:
    """Sync the one calendar of a link account."""
    source = next(iter(sources), None)
    if source is None:
        return {'status': 'no_calendar'}
    try:
        if target.ciphertext is None:
            raise calendar_secrets.UnreadableSecretError('the link was not stored')
        url = await asyncio.to_thread(calendar_secrets.unseal, target.ciphertext)
    except (calendar_secrets.TokenKeyError, calendar_secrets.UnreadableSecretError):
        return await _failed(ctx, project, target, 'secret_unreadable')
    try:
        got = await ics_fetch.fetch(url, source.sync_token)
    except ics_fetch.FetchError as exc:
        return await _failed(ctx, project, target, exc.code)
    if got.body is None:
        async with writing(ctx, project, target.account_key) as session:
            await repo.finish_account(session, project, target.account_key, None)
        return {'status': 'unchanged'}
    try:
        feed = await asyncio.to_thread(
            ics.parse,
            got.body,
            window=(plan.window[0].date(), plan.window[1].date()),
            keep_description=plan.keep_description,
            now=plan.now,
            fallback_zone=source.time_zone,
        )
    except ics.IcsError as exc:
        return await _failed(ctx, project, target, exc.code)
    async with writing(ctx, project, target.account_key) as session:
        upserted = await repo.upsert_events(session, project, source.source_key, feed.rows)
        deleted = await repo.delete_events_not_in(
            session, project, source.source_key, [r['external_id'] for r in feed.rows]
        )
        if feed.title or feed.time_zone != source.time_zone:
            await ics_repo.retitle_source(
                session,
                project,
                source.source_key,
                feed.title or source.title,
                feed.time_zone,
            )
        await repo.finish_source(session, project, source.source_key, got.validator)
        await repo.finish_account(session, project, target.account_key, None)
        await matching.match_changed(
            session, project, source.source_key, [r['external_id'] for r in feed.rows]
        )
    result: dict[str, Any] = {'sources': 1, 'upserted': upserted, 'deleted': deleted}
    if feed.capped or feed.skipped:
        result.update(capped=feed.capped, skipped=feed.skipped)
    return result
