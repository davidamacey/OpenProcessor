"""The calendar sync job (``library_calendar_sync``): one account's switched-on calendars, kept current.

Follows Google's "Synchronize resources efficiently" guide
(https://developers.google.com/workspace/calendar/api/guides/sync): a source with no sync token gets a full
``events.list`` (``singleEvents=false``, ``showDeleted=true``, paged), and the ``nextSyncToken`` of its last
page is kept; later passes send that token with the same parameters and get only what changed, deleted
entries included. A ``410 Gone`` means the token was dropped: a full sync runs again. The guide says to clear
the store first; here the full pass only deletes what Google no longer lists (``delete_events_not_in``) and
upserts the rest by ``uq_calendar_events_source_external``, because the store holds what is not Google's
(a person's confirmed matches hang on an entry by its key, and a wipe would cascade over them). A page is written in its own transaction before the next is asked for, so a killed job resumes
by repeating idempotent upserts (``uq_calendar_events_source_external``), and no database transaction is
open while Google is called.

A recurring entry comes from ``events.list`` once, as its first occurrence with its ``recurrence`` lines.
Its occurrences are not worked out here: Google lists them (``events.instances``,
https://developers.google.com/workspace/calendar/api/v3/reference/events/instances, ``timeMin``,
``timeMax``, ``maxResults``, ``pageToken``) for the library's window, from its oldest photo (a year back
when it has none) to a year ahead, and each is stored as an entry of its own keyed by its instance id. That
is done for the recurring entries a pass brought, and for every recurring entry of a calendar when the
stored window no longer covers the wanted one (an older photo arrived, or the end of the window is near).
At most :data:`MAX_INSTANCES` occurrences are kept per recurring entry; a rule that lists more is cut
there and counted in the result as ``capped``. A rule that never fires lists nothing. The window is stored
with the sync token, after every recurring entry of the pass has its occurrences, so a failed fetch leaves
both unwritten and the next pass repeats it.

Rate limits and 5xx answers are retried with exponential backoff and jitter capped at 64 s
(https://developers.google.com/workspace/calendar/api/guides/quota, tenacity ``wait_exponential_jitter``).
A revoked grant (``invalid_grant``), or a secret no key opens, sets the account to ``needs_reauth``, writes
a ``calendar.needs_reauth`` event to the project's feed and stops the account's sync: the person reconnects.

``description`` is stored only when the library setting ``calendar_store_descriptions`` is on, and is not
even asked for otherwise.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import functools
import uuid
from contextlib import asynccontextmanager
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
    from collections.abc import AsyncIterator, Callable, Mapping, Sequence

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
INSTANCE_PAGE: Final = 250
MAX_INSTANCES: Final = 2_000
"""The most occurrences kept of one recurring entry; Google's ``maxResults`` is at most 2,500 a page."""
NO_PHOTO_BEHIND: Final = dt.timedelta(days=365)
OLDEST_BEHIND: Final = dt.timedelta(days=365 * 30)
AHEAD: Final = dt.timedelta(days=365)
RENEW_WITHIN: Final = dt.timedelta(days=90)
"""The occurrences are listed again when the stored window ends within this of now."""


@dataclass
class Counts:
    upserted: int = 0
    deleted: int = 0
    resets: int = 0
    sources: int = 0
    capped: int = 0


@dataclass(frozen=True)
class Plan:
    """What one run of the job shares across its calendars."""

    keep_description: bool
    now: dt.datetime
    window: tuple[dt.datetime, dt.datetime]
    """The span the occurrences of recurring entries are wanted for."""
    account_key: int


class DisconnectedError(Exception):
    """The person disconnected the account while the job ran: nothing more is written for it."""


@asynccontextmanager
async def _writing(ctx: JobContext, project: uuid.UUID, account_key: int) -> AsyncIterator[Any]:
    """A session for a write of this job. The account must still be active, checked in the same
    transaction with a share lock (a disconnect waits for it), so no write lands after a disconnect.

    Raises:
        DisconnectedError: the account is no longer active or holds no secret.
    """
    async with ctx.session() as session:
        if not await repo.account_is_active(session, project, account_key):
            raise DisconnectedError
        yield session


def window_for(first_photo: dt.date | None, now: dt.datetime) -> tuple[dt.datetime, dt.datetime]:
    """From the day of the oldest photo (at most 30 years back; a year back with no photo) to a year ahead."""
    behind = (now - OLDEST_BEHIND).date()
    start = (
        now.date() - NO_PHOTO_BEHIND if first_photo is None else max(first_photo, behind)
    )  # fmt: skip
    return dt.datetime.combine(start, dt.time.min, tzinfo=dt.UTC), now + AHEAD


def _stale(source: repo.SourceRow, plan: Plan) -> bool:
    """Whether the occurrences of this calendar were listed for a narrower window than the wanted one."""
    return (
        source.instances_from is None
        or source.instances_to is None
        or plan.window[0] < source.instances_from
        or source.instances_to < plan.now + RENEW_WITHIN
    )


def _transient(error: BaseException) -> bool:
    return isinstance(error, google_api.GoogleError) and error.kind in (
        'rate_limited',
        'unavailable',
    )


async def _retrying(call: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """One call to Google in a thread, retried with backoff while Google limits or fails."""
    async for attempt in AsyncRetrying(
        retry=retry_if_exception(_transient),
        wait=BACKOFF,
        stop=stop_after_attempt(TRIES),
        reraise=True,
    ):
        with attempt:
            return await asyncio.to_thread(call)
    raise AssertionError('unreachable')  # pragma: no cover - AsyncRetrying always yields


async def _fetch(
    api: google_api.GoogleApi,
    calendar_id: str,
    sync_token: str | None,
    page_token: str | None,
    *,
    keep_description: bool,
) -> dict[str, Any]:
    return await _retrying(
        functools.partial(
            api.list_events,
            calendar_id,
            sync_token=sync_token,
            page_token=page_token,
            with_description=keep_description,
        )
    )


async def _instances_of(
    ctx: JobContext,
    project: uuid.UUID,
    api: google_api.GoogleApi,
    source: repo.SourceRow,
    master_id: str,
    plan: Plan,
    counts: Counts,
) -> bool:
    """List the occurrences of one recurring entry in the window and store them; the ones Google no longer
    lists go. ``False`` when the job was asked to stop before the end."""
    listed: list[str] = []
    page_token: str | None = None
    while not ctx.cancelled():
        page = await _retrying(
            functools.partial(
                api.list_instances,
                source.external_id,
                master_id,
                time_min=plan.window[0],
                time_max=plan.window[1],
                page_size=INSTANCE_PAGE,
                page_token=page_token,
                with_description=plan.keep_description,
            )
        )
        changes = [
            c
            for item in page.get('items', ())
            if (
                c := change_of(
                    item, source.time_zone, keep_description=plan.keep_description, now=plan.now
                )
            )
            and c.row is not None
        ]
        rows = [c.row for c in changes if c.row is not None][: MAX_INSTANCES - len(listed)]
        async with _writing(ctx, project, plan.account_key) as session:
            counts.upserted += await repo.upsert_events(session, project, source.source_key, rows)
        listed.extend(r['external_id'] for r in rows)
        page_token = page.get('nextPageToken')
        if page_token is None:
            break
        if len(listed) >= MAX_INSTANCES:
            counts.capped += 1
            logger.warning('calendar_instances_capped', limit=MAX_INSTANCES)
            break
    else:
        return False
    async with _writing(ctx, project, plan.account_key) as session:
        counts.deleted += await repo.delete_instances_not_in(
            session, project, source.source_key, master_id, listed
        )
    return True


async def _pass(
    ctx: JobContext,
    project: uuid.UUID,
    api: google_api.GoogleApi,
    source: repo.SourceRow,
    sync_token: str | None,
    plan: Plan,
) -> Counts:
    """One pass over a source: every page, the occurrences of its recurring entries, then the new sync
    token. ``gone`` is the caller's."""
    counts = Counts()
    seen: set[str] = set()
    masters: list[str] = []
    page_token: str | None = None
    next_token: str | None = None
    while not ctx.cancelled():
        page = await _fetch(
            api, source.external_id, sync_token, page_token, keep_description=plan.keep_description
        )
        changes = [
            c
            for item in page.get('items', ())
            if (
                c := change_of(
                    item, source.time_zone, keep_description=plan.keep_description, now=plan.now
                )
            )
        ]
        rows = [c.row for c in changes if c.row is not None]
        dropped = [c.external_id for c in changes if c.row is None]
        async with _writing(ctx, project, plan.account_key) as session:
            counts.upserted += await repo.upsert_events(session, project, source.source_key, rows)
            counts.deleted += await repo.delete_events(session, project, source.source_key, dropped)
        seen.update(r['external_id'] for r in rows)
        masters.extend(r['external_id'] for r in rows if r['recurrence'])
        page_token = page.get('nextPageToken')
        if page_token is None:
            next_token = page.get('nextSyncToken')
            break
    else:
        return counts
    widened = _stale(source, plan)
    async with _writing(ctx, project, plan.account_key) as session:
        if sync_token is None:
            counts.deleted += await repo.delete_events_not_in(
                session, project, source.source_key, sorted(seen)
            )
        if widened:
            masters = await repo.master_ids(session, project, source.source_key)
    for master_id in masters:
        if not await _instances_of(ctx, project, api, source, master_id, plan, counts):
            return counts
    async with _writing(ctx, project, plan.account_key) as session:
        await repo.finish_source(
            session, project, source.source_key, next_token, plan.window if widened else None
        )
    counts.sources = 1
    return counts


async def _sync_source(
    ctx: JobContext,
    project: uuid.UUID,
    api: google_api.GoogleApi,
    source: repo.SourceRow,
    plan: Plan,
) -> Counts:
    try:
        return await _pass(ctx, project, api, source, source.sync_token, plan)
    except google_api.GoogleError as exc:
        if exc.kind != 'gone':
            raise
    counts = await _pass(ctx, project, api, source, None, plan)
    counts.resets = 1
    return counts


async def _needs_reauth(
    ctx: JobContext, project: uuid.UUID, target: repo.SyncTarget, reason: str
) -> JobResult:
    async with _writing(ctx, project, target.account_key) as session:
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
            plan = Plan(
                (await settings.read_values(session, project)).calendar_store_descriptions,
                now,
                window_for(await repo.earliest_capture(session, project), now),
                target.account_key,
            )
        try:
            return await _run(ctx, project, target, sources, plan)
        except DisconnectedError:
            return {'status': 'disconnected'}


async def _run(
    ctx: JobContext,
    project: uuid.UUID,
    target: repo.SyncTarget,
    sources: Sequence[repo.SourceRow],
    plan: Plan,
) -> dict[str, Any] | JobResult:
    opened = await _open_api(target)
    if isinstance(opened, str):
        if opened == 'google_client_missing':
            async with _writing(ctx, project, target.account_key) as session:
                await repo.finish_account(session, project, target.account_key, opened)
            return JobResult({'status': 'failed', 'reason': opened}, with_errors=True)
        return await _needs_reauth(ctx, project, target, opened)
    try:
        return await _sync_sources(ctx, project, opened, target, sources, plan)
    finally:
        await asyncio.to_thread(opened.close)


async def _sync_sources(
    ctx: JobContext,
    project: uuid.UUID,
    api: google_api.GoogleApi,
    target: repo.SyncTarget,
    sources: Sequence[repo.SourceRow],
    plan: Plan,
) -> dict[str, Any] | JobResult:
    total = Counts()
    last_error: str | None = None
    for done, source in enumerate(sources):
        if ctx.cancelled():
            break
        try:
            got = await _sync_source(ctx, project, api, source, plan)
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
        total.capped += got.capped
        await ctx.progress(done + 1, len(sources), 'calendars', {'upserted': total.upserted})
    async with _writing(ctx, project, target.account_key) as session:
        await repo.finish_account(session, project, target.account_key, last_error)
    result = {
        'sources': total.sources,
        'upserted': total.upserted,
        'deleted': total.deleted,
        'resets': total.resets,
    }
    if total.capped:
        result['capped'] = total.capped
    return JobResult(result, with_errors=True) if last_error else result
