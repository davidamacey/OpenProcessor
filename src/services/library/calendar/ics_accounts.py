"""Adding a calendar from an ICS file (a snapshot) or a secret link (polled), the two ICS accounts.

A file is read at once: the request holds at most :data:`ics_fetch.MAX_BYTES` bytes, parsed in a thread, and its
entries stored in one transaction. A link is only checked at once (https, a public address, ``ics_fetch.check_url``),
its address sealed like a token (Fernet, ``secrets.seal``: it is a secret, anyone holding it can read the calendar)
and the first fetch left to the sync job, which the tick repeats every 15 minutes with ``ETag``. Neither account
asks for Google, and a person disconnects either like any account.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from src.core.logging import get_logger
from src.db.repos import library_calendar as repo, library_calendar_ics as ics_repo
from src.db.session import project_tx
from src.services.library import settings
from src.services.library.calendar import (
    ics,
    ics_fetch,
    matching,
    secrets as calendar_secrets,
    sources,
)
from src.services.library.calendar.accounts import to_wire
from src.services.library.calendar.sync_common import window_for
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.config_common import ErrorCode
    from src.schemas.curation.library_calendar import CalendarAccount

logger = get_logger(__name__)

MAX_ACCOUNTS = 20
"""The most ICS accounts (files and links) one library holds."""
NAME_LENGTH = 120


def _name(text: str | None, fallback: str) -> str:
    return ((text or '').strip() or fallback)[:NAME_LENGTH]


async def _inputs(
    session: AsyncSession, project: uuid.UUID
) -> tuple[bool, dt.datetime, tuple[dt.date, dt.date]]:
    """``(keep_description, now, window)`` and the room left for one more account."""
    now = dt.datetime.now(dt.UTC)
    async with project_tx(session, project):
        if await ics_repo.count_accounts(session, project) >= MAX_ACCOUNTS:
            raise rejection(
                409,
                'calendar_account_limit',
                f'a library holds at most {MAX_ACCOUNTS} calendar files and links',
            )
        keep = (await settings.read_values(session, project)).calendar_store_descriptions
        first = await repo.earliest_capture(session, project)
    start, stop = window_for(first, now)
    return keep, now, (start.date(), stop.date())


def _refused(code: ErrorCode, message: str) -> Exception:
    status = 413 if code == 'ics_too_large' else 422
    return rejection(status, code, message)


async def add_file(
    session: AsyncSession, project: uuid.UUID, filename: str | None, data: bytes
) -> CalendarAccount:
    """Store the entries of an uploaded ICS file as a new account.

    Raises:
        RequestRejectedError: ``409 calendar_account_limit``; ``422 ics_invalid``; ``413 ics_too_large``.
    """
    if len(data) > ics_fetch.MAX_BYTES:
        raise _refused('ics_too_large', 'this calendar file is too large')
    keep, now, window = await _inputs(session, project)
    try:
        feed = await asyncio.to_thread(
            ics.parse, data, window=window, keep_description=keep, now=now
        )
    except ics.IcsError as exc:
        raise _refused(exc.code, str(exc)) from exc
    stem = (filename or '').rsplit('/', 1)[-1].removesuffix('.ics').removesuffix('.ICS')
    name = _name(feed.title, _name(stem, 'Calendar file'))
    async with project_tx(session, project):
        account, source_key = await ics_repo.create_account(
            session,
            project,
            provider='ics_file',
            display_name=name,
            ciphertext=None,
            key_id=None,
            title=name,
            time_zone=feed.time_zone,
        )
        await repo.upsert_events(session, project, source_key, feed.rows)
        await repo.finish_source(session, project, source_key, None)
        await repo.finish_account(session, project, account.account_key, None)
        await matching.match_changed(
            session, project, source_key, [r['external_id'] for r in feed.rows]
        )
    logger.info(
        'calendar_file_added', entries=len(feed.rows), capped=feed.capped, skipped=feed.skipped
    )
    return to_wire(account)


async def add_link(session: AsyncSession, project: uuid.UUID, url: str) -> CalendarAccount:
    """Store a calendar link as a new account and start its first fetch.

    Raises:
        RequestRejectedError: ``422 calendar_url_denied`` for a link that is not https or points inside
            this deployment, ``422 ics_unreachable`` for a name that does not resolve,
            ``409 calendar_account_limit``, ``503 calendar_secrets_unavailable`` without the token key.
    """
    await _inputs(session, project)
    try:
        checked = await asyncio.to_thread(ics_fetch.check_url, url)
    except ics_fetch.FetchError as exc:
        raise _refused(exc.code, str(exc)) from exc
    try:
        sealed = await asyncio.to_thread(calendar_secrets.seal, checked.url)
    except calendar_secrets.TokenKeyError as exc:
        raise rejection(
            503,
            'calendar_secrets_unavailable',
            'the calendar token key is not available, so a link cannot be stored',
        ) from exc
    host = urlsplit(checked.url).hostname or 'Calendar link'
    async with project_tx(session, project):
        account, _ = await ics_repo.create_account(
            session,
            project,
            provider='ics_url',
            display_name=_name(host, 'Calendar link'),
            ciphertext=sealed.ciphertext,
            key_id=sealed.key_id,
            title=_name(host, 'Calendar link'),
            time_zone='UTC',
        )
    await sources.start_sync(session, project, str(account.account_id))
    return to_wire(account)
