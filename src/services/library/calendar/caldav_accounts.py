"""Connecting a CalDAV account: a server address, a user name and an app password.

The connection (the three values as one JSON text) is sealed like a Google token (Fernet, ``secrets.seal``) before
the server is called, so a library with no usable key refuses at once and the password is never kept in clear. The
server is then asked for the person's calendars in a thread, with no database session open (:mod:`caldav` holds the
address rule); only a server that accepted the password and listed a calendar of entries stores anything. The
calendars are listed switched off, as Google's are: the person picks which to sync (``sources.py``). Connecting
again with the same server and user name replaces the sealed connection of that account (a new password after the
old was refused), keeping its calendars, entries and sync tokens. The server address and user name of an account
read back for that form (:func:`connection`), never the password. Disconnect and purge are the account route's
(``accounts.disconnect``): there is no grant to revoke, the secret is deleted. The answer never holds the password.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from src.core.logging import get_logger
from src.db.repos import library_calendar as repo, library_calendar_caldav as caldav_repo
from src.db.session import project_tx
from src.schemas.curation.library_calendar import CaldavConnection
from src.services.library.calendar import caldav as dav, client_keys as calendar_keys
from src.services.library.calendar.accounts import account_uuid, not_found, to_wire
from src.services.library.calendar.ics_accounts import MAX_ACCOUNTS, NAME_LENGTH
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.library_calendar import CaldavRequest, CalendarAccount

logger = get_logger(__name__)

_STATUS = {
    'caldav_auth_failed': 422,
    'calendar_url_denied': 422,
    'caldav_unreachable': 502,
    'caldav_refused': 502,
}


def _subject(creds: dav.Credentials) -> str:
    return f'{(urlsplit(creds.server_url).hostname or "").lower()}|{creds.username}'


def _name(creds: dav.Credentials) -> str:
    host = urlsplit(creds.server_url).hostname or 'CalDAV'
    return f'{creds.username} @ {host}'[:NAME_LENGTH]


def _rejected(exc: dav.DavError) -> Exception:
    return rejection(_STATUS[exc.code], exc.code, str(exc))


async def connection(
    session: AsyncSession, project: uuid.UUID, account_id: str
) -> CaldavConnection:
    """The server address and user name a CalDAV account was connected with.

    Raises:
        RequestRejectedError: ``404 not_found`` for no CalDAV account of that id or one with no readable
            stored connection; ``503 calendar_secrets_unavailable`` without the token key.
    """
    async with project_tx(session, project):
        row = await repo.get_account(session, project, account_uuid(account_id))
        if row is None or row.provider != 'caldav':
            raise not_found(account_id)
        ciphertext, _ = await repo.secret_of(session, project, row.account_key)
    if ciphertext is None:
        raise not_found(account_id)
    try:
        secret = await asyncio.to_thread(calendar_keys.unseal, ciphertext)
        creds = dav.Credentials.from_secret(secret)
    except calendar_keys.TokenKeyError as exc:
        raise rejection(503, 'calendar_secrets_unavailable', str(exc)) from None
    except (calendar_keys.UnreadableSecretError, ValueError):
        raise not_found(account_id) from None
    return CaldavConnection(server_url=creds.server_url, username=creds.username)


async def connect(
    session: AsyncSession, project: uuid.UUID, body: CaldavRequest
) -> CalendarAccount:
    """Connect (or reconnect) a CalDAV account and list its calendars.

    Raises:
        RequestRejectedError: ``409 calendar_account_limit``; ``503 calendar_secrets_unavailable`` without the
            token key; ``422 calendar_url_denied`` for an address that is not https or points inside this
            deployment; ``422 caldav_auth_failed`` when the server refuses the user name or password;
            ``502 caldav_unreachable`` and ``502 caldav_refused`` for a server that does not answer or does not
            speak CalDAV or lists no calendar of entries.
    """
    creds = dav.Credentials(
        body.server_url.strip(), body.username.strip(), body.password.get_secret_value()
    )
    subject = _subject(creds)
    async with project_tx(session, project):
        known = await caldav_repo.find_by_subject(session, project, subject)
        if known is None and await caldav_repo.count_accounts(session, project) >= MAX_ACCOUNTS:
            raise rejection(
                409,
                'calendar_account_limit',
                f'a library holds at most {MAX_ACCOUNTS} CalDAV accounts',
            )
    try:
        sealed = await asyncio.to_thread(calendar_keys.seal, creds.to_secret())
    except calendar_keys.TokenKeyError as exc:
        raise rejection(
            503,
            'calendar_secrets_unavailable',
            'the calendar token key is not available, so a connection cannot be stored',
        ) from exc
    try:
        calendars = await asyncio.to_thread(dav.list_calendars, creds)
    except dav.DavError as exc:
        logger.warning('caldav_connect_failed', reason=exc.code)
        raise _rejected(exc) from None
    async with project_tx(session, project):
        row = await caldav_repo.find_by_subject(session, project, subject)
        if row is None:
            row = await caldav_repo.create_account(
                session,
                project,
                subject=subject,
                display_name=_name(creds),
                ciphertext=sealed.ciphertext,
                key_id=sealed.key_id,
            )
        else:
            await repo.replace_secret(
                session,
                project,
                row.account_key,
                display_name=_name(creds),
                ciphertext=sealed.ciphertext,
                key_id=sealed.key_id,
                scopes=[],
            )
        await repo.upsert_sources(session, project, row.account_key, calendars)
        saved = await repo.get_account(session, project, row.account_id)
    assert saved is not None
    logger.info('caldav_connected', calendars=len(calendars))
    return to_wire(saved)
