"""The sync of a CalDAV account, the CalDAV branch of the job ``library_calendar_sync``.

Each switched-on calendar is asked first for what changed since its stored sync token (the ``sync-collection``
report of RFC 6578, ``caldav.py``): nothing new ends the pass for that calendar at the cost of one request. A
change (or the first pass, or a window of expanded occurrences that moved, ``window_is_stale``) reads the whole
calendar: the objects are merged into one calendar, read by the ICS reader (``ics.parse_calendar``: the entries
of the window, a repeating entry as its occurrences) and written in one guarded transaction, the entries the
server no longer lists deleted. A server that has no incremental report keeps no token, so every pass would be a
full read: such a calendar is read at most once an hour (:data:`FULL_POLL_EVERY`), and a pass inside the hour
reports nothing new. No network call is made under a database transaction.

A refused password sets the account to ``needs_reauth`` (the person connects again with the new one, which
replaces the sealed connection); any other failure of one calendar sets ``last_error`` to a word, never to text
of the server, and the next tick tries again.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from typing import TYPE_CHECKING, Any, Final

from src.core.logging import get_logger
from src.db.repos import library_calendar as repo
from src.services.library.calendar import caldav as dav, ics, matching, secrets as calendar_secrets
from src.services.library.calendar.sync_common import Counts, needs_reauth, window_is_stale, writing
from src.tasks.runtime.context import JobResult


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from src.services.library.calendar.sync_common import Plan
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

FULL_POLL_EVERY: Final = dt.timedelta(hours=1)
"""The least time between two full reads of a calendar on a server with no incremental report."""


def _credentials(target: repo.SyncTarget) -> dav.Credentials | None:
    if target.ciphertext is None:
        return None
    try:
        return dav.Credentials.from_secret(calendar_secrets.unseal(target.ciphertext))
    except (calendar_secrets.TokenKeyError, calendar_secrets.UnreadableSecretError, ValueError):
        return None


def _rows_of(texts: Sequence[str], source: repo.SourceRow, plan: Plan) -> ics.Feed:
    """The rows of what a pass read: the objects merged, then read as one ICS calendar (blocking: a thread)."""
    merged, unreadable = dav.merge(texts)
    feed = ics.parse_calendar(
        merged,
        window=(plan.window[0].date(), plan.window[1].date()),
        keep_description=plan.keep_description,
        now=plan.now,
        fallback_zone=source.time_zone,
    )
    feed.skipped += unreadable
    return feed


def _skip_full_poll(source: repo.SourceRow, plan: Plan) -> bool:
    return (
        source.sync_token is None
        and source.full_synced_at is not None
        and plan.now - source.full_synced_at < FULL_POLL_EVERY
        and not window_is_stale(source, plan)
    )


async def _sync_source(
    ctx: JobContext,
    project: uuid.UUID,
    target: repo.SyncTarget,
    creds: dav.Credentials,
    source: repo.SourceRow,
    plan: Plan,
) -> Counts:
    if _skip_full_poll(source, plan):
        return Counts()
    stale = window_is_stale(source, plan)
    pulled = await asyncio.to_thread(
        dav.pull, creds, source.external_id, source.sync_token, force=stale
    )
    if pulled.unchanged:
        async with writing(ctx, project, target.account_key) as session:
            await repo.finish_source(session, project, source.source_key, pulled.sync_token)
        return Counts(sources=1)
    feed = await asyncio.to_thread(_rows_of, pulled.texts, source, plan)
    ids = [r['external_id'] for r in feed.rows]
    async with writing(ctx, project, target.account_key) as session:
        counts = Counts(sources=1, capped=feed.capped + feed.skipped)
        counts.upserted = await repo.upsert_events(session, project, source.source_key, feed.rows)
        counts.deleted = await repo.delete_events_not_in(session, project, source.source_key, ids)
        await repo.finish_source(
            session, project, source.source_key, pulled.sync_token, plan.window
        )
        await matching.match_changed(session, project, source.source_key, ids)
    return counts


async def run(
    ctx: JobContext,
    project: uuid.UUID,
    target: repo.SyncTarget,
    sources: Sequence[repo.SourceRow],
    plan: Plan,
) -> dict[str, Any] | JobResult:
    """Sync the switched-on calendars of one CalDAV account."""
    creds = await asyncio.to_thread(_credentials, target)
    if creds is None:
        return await needs_reauth(ctx, project, target, 'secret_unreadable')
    total = Counts()
    last_error: str | None = None
    for done, source in enumerate(sources):
        if ctx.cancelled():
            break
        try:
            got = await _sync_source(ctx, project, target, creds, source, plan)
        except dav.DavError as exc:
            if exc.code == 'caldav_auth_failed':
                return await needs_reauth(ctx, project, target, exc.code)
            last_error = exc.code
            logger.warning('caldav_source_failed', reason=exc.code)
            continue
        except ics.IcsError as exc:
            last_error = exc.code
            logger.warning('caldav_source_failed', reason=exc.code)
            continue
        total.upserted += got.upserted
        total.deleted += got.deleted
        total.sources += got.sources
        total.capped += got.capped
        await ctx.progress(done + 1, len(sources), 'calendars', {'upserted': total.upserted})
    async with writing(ctx, project, target.account_key) as session:
        await repo.finish_account(session, project, target.account_key, last_error)
    result: dict[str, Any] = {
        'sources': total.sources,
        'upserted': total.upserted,
        'deleted': total.deleted,
    }
    if total.capped:
        result['capped'] = total.capped
    return JobResult(result, with_errors=True) if last_error else result
