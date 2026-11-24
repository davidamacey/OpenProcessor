"""The calendar sync job (``library_calendar_sync``): one account's switched-on calendars, kept current.

Follows Google's "Synchronize resources efficiently" guide
(https://developers.google.com/workspace/calendar/api/guides/sync): a source with no sync token gets a full
``events.list`` (``singleEvents=false``, ``showDeleted=true``, paged), and the ``nextSyncToken`` of its last
page is kept; later passes send that token with the same parameters and get only what changed, deleted
entries included. A ``410 Gone`` means the token was dropped: the source's entries are wiped and a full sync
runs again. A page is written in its own transaction before the next is asked for, so a killed job resumes
by repeating idempotent upserts (``uq_calendar_events_source_external``), and no database transaction is
open while Google is called.

Rate limits and 5xx answers are retried with exponential backoff and jitter capped at 64 s
(https://developers.google.com/workspace/calendar/api/guides/quota, tenacity ``wait_exponential_jitter``).
A revoked grant (``invalid_grant``), or a secret no key opens, sets the account to ``needs_reauth``, writes
a ``calendar.needs_reauth`` event to the project's feed and stops the account's sync: the person reconnects.

``description`` is stored only when the library setting ``calendar_store_descriptions`` is on, and is not
even asked for otherwise. Recurring entries are stored as their first occurrence with their rule lines; the
occurrences are made when a window is read (:mod:`src.domain.calendar_recurrence`).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from src.core.logging import get_logger
from src.db.repos import library_calendar as repo
from src.domain.calendar_events import change_of
from src.services.events.publish import apublish
from src.services.jobs.bound import bound_job_project
from src.services.library import settings
from src.services.library.calendar import google_api, secrets as calendar_secrets
from src.tasks.runtime.context import JobResult


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

BACKOFF: Final = wait_exponential_jitter(multiplier=2, max=64)
"""The wait between two tries of a call Google answered with a rate limit or a 5xx."""
TRIES: Final = 5
REAUTH_EVENT: Final = 'calendar.needs_reauth'
EVENT_TOPIC: Final = 'calendar'
ERROR_WORDS: Final[Mapping[str, str]] = {
    'rate_limited': 'google_rate_limited',
    'unavailable': 'google_unavailable',
    'refused': 'google_refused',
    'gone': 'google_unavailable',
}
"""The ``last_error`` an account shows after a pass that ended with a Google error (a code, never text)."""


@dataclass
class Counts:
    upserted: int = 0
    deleted: int = 0
    resets: int = 0
    sources: int = 0


def _transient(error: BaseException) -> bool:
    return isinstance(error, google_api.GoogleError) and error.kind in (
        'rate_limited',
        'unavailable',
    )


async def _fetch(
    api: google_api.GoogleApi,
    calendar_id: str,
    sync_token: str | None,
    page_token: str | None,
    *,
    keep_description: bool,
) -> dict[str, Any]:
    """One page of ``events.list`` in a thread, retried with backoff while Google limits or fails."""
    async for attempt in AsyncRetrying(
        retry=retry_if_exception(_transient),
        wait=BACKOFF,
        stop=stop_after_attempt(TRIES),
        reraise=True,
    ):
        with attempt:
            return await asyncio.to_thread(
                api.list_events,
                calendar_id,
                sync_token=sync_token,
                page_token=page_token,
                with_description=keep_description,
            )
    raise AssertionError('unreachable')  # pragma: no cover - AsyncRetrying always yields


async def _pass(
    ctx: JobContext,
    project: uuid.UUID,
    api: google_api.GoogleApi,
    source: repo.SourceRow,
    sync_token: str | None,
    *,
    keep_description: bool,
    now: dt.datetime,
) -> Counts:
    """One pass over a source: every page, then the new sync token. ``gone`` is the caller's."""
    counts = Counts()
    seen: set[str] = set()
    page_token: str | None = None
    next_token: str | None = None
    while not ctx.cancelled():
        page = await _fetch(
            api, source.external_id, sync_token, page_token, keep_description=keep_description
        )
        changes = [
            c
            for item in page.get('items', ())
            if (c := change_of(item, source.time_zone, keep_description=keep_description, now=now))
        ]
        rows = [c.row for c in changes if c.row is not None]
        dropped = [c.external_id for c in changes if c.row is None]
        async with ctx.session() as session:
            counts.upserted += await repo.upsert_events(session, project, source.source_key, rows)
            counts.deleted += await repo.delete_events(session, project, source.source_key, dropped)
        seen.update(r['external_id'] for r in rows)
        page_token = page.get('nextPageToken')
        if page_token is None:
            next_token = page.get('nextSyncToken')
            break
    else:
        return counts
    async with ctx.session() as session:
        if sync_token is None:
            counts.deleted += await repo.delete_events_not_in(
                session, project, source.source_key, sorted(seen)
            )
        await repo.finish_source(session, project, source.source_key, next_token)
    counts.sources = 1
    return counts


async def _sync_source(
    ctx: JobContext,
    project: uuid.UUID,
    api: google_api.GoogleApi,
    source: repo.SourceRow,
    *,
    keep_description: bool,
    now: dt.datetime,
) -> Counts:
    try:
        return await _pass(
            ctx, project, api, source, source.sync_token,
            keep_description=keep_description, now=now,
        )  # fmt: skip
    except google_api.GoogleError as exc:
        if exc.kind != 'gone':
            raise
    async with ctx.session() as session:
        await repo.wipe_events(session, project, source.source_key)
    counts = await _pass(
        ctx, project, api, source, None, keep_description=keep_description, now=now
    )
    counts.resets = 1
    return counts


async def _needs_reauth(
    ctx: JobContext, project: uuid.UUID, target: repo.SyncTarget, reason: str
) -> JobResult:
    async with ctx.session() as session:
        await repo.mark_needs_reauth(session, project, target.account_key, reason)
        await apublish(
            REAUTH_EVENT,
            {'topic': EVENT_TOPIC, 'account_id': str(target.account_id)},
            project=project,
            session=session,
        )
    logger.warning('calendar_needs_reauth', reason=reason)
    return JobResult({'status': 'needs_reauth', 'reason': reason}, with_errors=True)


async def _open_api(target: repo.SyncTarget) -> google_api.GoogleApi | str:
    """The Google client of the account, or the ``last_error`` word that says why there is none."""
    if target.ciphertext is None:
        return 'secret_unreadable'
    try:
        token = await asyncio.to_thread(calendar_secrets.unseal, target.ciphertext)
        client = await asyncio.to_thread(calendar_secrets.read_google_client)
    except (calendar_secrets.TokenKeyError, calendar_secrets.UnreadableSecretError):
        return 'secret_unreadable'
    except calendar_secrets.GoogleClientError:
        return 'google_client_missing'
    if client is None:
        return 'google_client_missing'
    return google_api.GoogleApi(client, token)


async def run_account_sync(ctx: JobContext) -> dict[str, Any] | JobResult:
    """``library_calendar_sync``: sync the switched-on calendars of ``params['account_id']``."""
    account_id = uuid.UUID(str(ctx.params['account_id']))
    now = dt.datetime.now(dt.UTC)
    async with bound_job_project(ctx) as project:
        async with ctx.session() as session:
            target = await repo.sync_target(session, project, account_id)
            if target is None or target.provider != 'google':
                return {'status': 'gone'}
            if target.status != 'active':
                return {'status': target.status}
            sources = await repo.sources_of(session, project, target.account_key, enabled_only=True)
            keep_description = (
                await settings.read_values(session, project)
            ).calendar_store_descriptions
        opened = await _open_api(target)
        if isinstance(opened, str):
            if opened == 'google_client_missing':
                async with ctx.session() as session:
                    await repo.finish_account(session, project, target.account_key, opened)
                return JobResult({'status': 'failed', 'reason': opened}, with_errors=True)
            return await _needs_reauth(ctx, project, target, opened)
        try:
            return await _sync_sources(ctx, project, opened, target, sources, keep_description, now)
        finally:
            await asyncio.to_thread(opened.close)


async def _sync_sources(
    ctx: JobContext,
    project: uuid.UUID,
    api: google_api.GoogleApi,
    target: repo.SyncTarget,
    sources: list[repo.SourceRow],
    keep_description: bool,
    now: dt.datetime,
) -> dict[str, Any] | JobResult:
    total = Counts()
    last_error: str | None = None
    for done, source in enumerate(sources):
        if ctx.cancelled():
            break
        try:
            got = await _sync_source(
                ctx, project, api, source, keep_description=keep_description, now=now
            )
        except google_api.GoogleError as exc:
            if exc.kind == 'revoked':
                return await _needs_reauth(ctx, project, target, 'grant_revoked')
            last_error = ERROR_WORDS.get(exc.kind, 'google_refused')
            logger.warning('calendar_source_failed', kind=exc.kind)
            continue
        total.upserted += got.upserted
        total.deleted += got.deleted
        total.resets += got.resets
        total.sources += got.sources
        await ctx.progress(done + 1, len(sources), 'calendars', {'upserted': total.upserted})
    async with ctx.session() as session:
        await repo.finish_account(session, project, target.account_key, last_error)
    result = {
        'sources': total.sources,
        'upserted': total.upserted,
        'deleted': total.deleted,
        'resets': total.resets,
    }
    return JobResult(result, with_errors=True) if last_error else result
