"""Calendar accounts of a library: the list, the Google sign-in and, with it, a reconnect.

``start_google`` and ``complete_google`` are the two halves of the consent flow of :mod:`google_auth`.
A reconnect is the same pair with ``account_id`` set at ``start``: ``complete`` then replaces that
account's sealed secret and sets it active again, keeping its calendars, events and sync tokens. A
person who signs in to a different Google account than the one being reconnected is refused
(``409 oauth_account_mismatch``) and the new grant is revoked, so one row never mixes two people's
calendars.

No database session is held across a call to Google: the account is read and released, Google is
called in a thread, and the rows are written in a second transaction. A failure after Google issued
a grant revokes it again (a cancelled request too), so no grant is left that nothing stores, unless
another stored account holds the same Google person (:mod:`grants`).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING

from src.core.logging import get_logger
from src.db.repos import library_calendar as repo
from src.db.repos.library_calendar import Counts
from src.db.session import project_tx
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.library_calendar import (
    CalendarAccount,
    CalendarAccounts,
    CalendarDisconnect,
    CalendarLabels,
    OAuthStart,
)
from src.services.library.calendar import (
    google_api,
    google_auth,
    grants,
    secrets as calendar_secrets,
)
from src.services.rejections import rejection


if TYPE_CHECKING:
    import datetime as dt

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.calendar_remote import RemoteCalendar
from src.domain.calendar_words import (
    DECIDED_BY_LABELS,
    MATCH_STATE_LABELS,
    PROVIDER_LABELS,
    STATE_LABELS,
)


logger = get_logger(__name__)

DEFAULT_ACCOUNT_NAME = 'Google Calendar'


def _iso(moment: dt.datetime | None) -> str | None:
    return None if moment is None else moment.isoformat().replace('+00:00', 'Z')


def to_wire(row: repo.AccountRow) -> CalendarAccount:
    return CalendarAccount(
        account_id=str(row.account_id),
        provider=row.provider,
        display_name=row.display_name,
        status=row.status,
        last_sync_at=_iso(row.last_sync_at),
        last_error=row.last_error,
        sources_enabled=row.sources_enabled,
        n_events=row.n_events,
        n_matches=row.n_matches,
    )


def not_found(account_id: str) -> Exception:
    return rejection(404, 'not_found', f'no calendar account {account_id}')


def account_uuid(account_id: str) -> uuid.UUID:
    """The uuid of a wire account id; a 404 when it is not one."""
    parsed = parse_dashed(account_id)
    if parsed is None:
        raise not_found(account_id)
    return parsed


async def list_accounts(session: AsyncSession, project: uuid.UUID) -> CalendarAccounts:
    """The project's accounts, and whether the owner has set up the Google client."""
    async with project_tx(session, project):
        rows = await repo.list_accounts(session, project)
    return CalendarAccounts(
        accounts=[to_wire(r) for r in rows],
        google_client_configured=await asyncio.to_thread(calendar_secrets.google_client_configured),
        labels=CalendarLabels(
            providers=dict(PROVIDER_LABELS),
            states=dict(STATE_LABELS),
            match_states=dict(MATCH_STATE_LABELS),
            decided_by=dict(DECIDED_BY_LABELS),
        ),
    )


async def _require_token_key() -> None:
    """Fail before Google is called when the key that would seal the token cannot be used."""
    try:
        await asyncio.to_thread(calendar_secrets.load_keys)
    except calendar_secrets.TokenKeyError as exc:
        raise rejection(503, 'calendar_secrets_unavailable', str(exc)) from None


async def start_google(
    session: AsyncSession, project: uuid.UUID, slug: str, account_id: str | None
) -> OAuthStart:
    """The consent address of a new connection, or of the reconnect of ``account_id``.

    Raises:
        RequestRejectedError: ``404 not_found`` (no such Google account to reconnect),
            ``409 google_client_missing``, ``503 calendar_secrets_unavailable`` and
            ``503 calendar_state_unavailable``.
    """
    if account_id is not None:
        async with project_tx(session, project):
            row = await repo.get_account(session, project, account_uuid(account_id))
        if row is None or row.provider != 'google':
            raise not_found(account_id)
    await _require_token_key()
    address, state, redirect, expires = await google_auth.begin(slug, account_id)
    return OAuthStart(
        authorization_url=address,
        state=state,
        redirect_uri=redirect,
        expires_at=_iso(expires) or '',
        browser_hint=google_auth.browser_hint(),
    )


def _identity(calendars: list[RemoteCalendar]) -> str:
    """The Google account's name: the id of its primary calendar is its address."""
    for calendar in calendars:
        if calendar.primary:
            return calendar.external_id
    return calendars[0].title if calendars else DEFAULT_ACCOUNT_NAME


def _list_calendars(
    client: calendar_secrets.GoogleClient, refresh_token: str
) -> list[RemoteCalendar]:
    api = google_api.GoogleApi(client, refresh_token)
    try:
        return api.list_calendars()
    finally:
        api.close()


async def complete_google(
    session: AsyncSession, project: uuid.UUID, slug: str, redirected_url: str
) -> CalendarAccount:
    """Finish a sign-in from the address Google sent the person back to.

    Raises:
        RequestRejectedError: ``400 oauth_state_invalid``, ``400 oauth_cancelled``,
            ``400 oauth_scope_missing``, ``409 oauth_account_mismatch``, ``404 not_found`` (the
            reconnected account is gone), ``502 oauth_exchange_failed``, ``409 google_client_missing``,
            ``503 calendar_secrets_unavailable``, ``503 calendar_state_unavailable``.
    """
    returned = google_auth.parse_return(redirected_url)
    kept = await google_auth.consume_state(returned.state, slug)
    if returned.error is not None:
        raise google_auth.refuse_cancelled(returned.error)
    if returned.code is None:
        raise google_auth.invalid_state()
    google_auth.refuse_missing_scopes(returned.scopes)
    await _require_token_key()
    client = await google_auth.client_or_refuse()
    grant = await google_auth.exchange(client, kept, returned.code)
    try:
        return await _store_grant(session, project, client, grant, kept.account_id)
    except BaseException:
        # a cancelled request (the client went away, a worker is stopping) must not leave a grant that
        # nothing stores: the shield lets the revoke finish even if the cancel arrives a second time
        await asyncio.shield(grants.revoke_unless_held(grant.subject, grant.refresh_token))
        raise


async def _store_grant(
    session: AsyncSession,
    project: uuid.UUID,
    client: calendar_secrets.GoogleClient,
    grant: google_api.TokenGrant,
    reconnect_id: str | None,
) -> CalendarAccount:
    try:
        calendars = await asyncio.to_thread(_list_calendars, client, grant.refresh_token)
    except google_api.GoogleError as exc:
        logger.warning('calendar_list_failed', kind=exc.kind)
        raise rejection(
            502, 'oauth_exchange_failed', 'Google signed you in but would not list your calendars'
        ) from None
    name = _identity(calendars)
    sealed = await asyncio.to_thread(calendar_secrets.seal, grant.refresh_token)
    scopes = sorted(grant.scopes)
    async with project_tx(session, project):
        if reconnect_id is None:
            row = await repo.upsert_google_account(
                session,
                project,
                subject=grant.subject,
                display_name=name,
                ciphertext=sealed.ciphertext,
                key_id=sealed.key_id,
                scopes=scopes,
            )
        else:
            row = await _reconnected_account(session, project, grant.subject, name, reconnect_id)
            await repo.replace_secret(
                session,
                project,
                row.account_key,
                display_name=name,
                ciphertext=sealed.ciphertext,
                key_id=sealed.key_id,
                scopes=scopes,
            )
        await repo.upsert_sources(session, project, row.account_key, calendars)
        saved = await repo.get_account(session, project, row.account_id)
    assert saved is not None
    return to_wire(saved)


async def _reconnected_account(
    session: AsyncSession, project: uuid.UUID, subject: str, name: str, reconnect_id: str
) -> repo.AccountRow:
    """The account being reconnected, which the signed-in Google account (same OpenID ``sub``, not the
    same address: an address can change) must be."""
    row = await repo.get_account(session, project, account_uuid(reconnect_id))
    if row is None:
        raise not_found(reconnect_id)
    if row.provider_subject != subject:
        raise rejection(
            409,
            'oauth_account_mismatch',
            f'you signed in as {name}, but this connection is for {row.display_name}',
        )
    return row


async def _revoke_at_google(ciphertext: bytes | None, row: repo.AccountRow) -> bool:
    """Revoke the grant the sealed token stands for. ``False`` when there is none, when no key opens it,
    when another stored account holds the same Google person (Google's revoke would end that grant
    too, so only the local secret goes) or when Google cannot be reached; the person's disconnect goes
    ahead either way, and the account page of Google still lists the app to remove by hand."""
    if ciphertext is None or row.provider != 'google':
        return False
    try:
        token = await asyncio.to_thread(calendar_secrets.unseal, ciphertext)
    except (calendar_secrets.TokenKeyError, calendar_secrets.UnreadableSecretError):
        return False
    return await grants.revoke_unless_held(row.provider_subject, token, account_key=row.account_key)


async def disconnect(
    session: AsyncSession,
    project: uuid.UUID,
    account_id: str,
    *,
    purge: bool,
    dry_run: bool,
) -> CalendarDisconnect:
    """Disconnect an account: revoke its grant at Google and delete its secret.

    ``purge=False`` keeps the stored entries as a frozen snapshot and deletes only the secret (the
    account is then ``disabled``). ``purge=True`` deletes the account with its calendars, entries and
    matches and answers what it deleted. ``dry_run`` changes nothing, calls nobody and answers the counts
    a purge would delete (zero when ``purge`` is false), so the screen can show them before the person
    confirms.

    Raises:
        RequestRejectedError: ``404 not_found``.
    """
    wanted = account_uuid(account_id)
    async with project_tx(session, project):
        row = await repo.get_account(session, project, wanted)
        if row is None:
            raise not_found(account_id)
        held = await repo.counts_of(session, project, row.account_key)
        ciphertext, _ = await repo.secret_of(session, project, row.account_key)
    if dry_run:
        return _answer(revoked=False, counts=held, purge=purge)
    async with project_tx(session, project):
        # a sync running now writes nothing after this commit, and the revoke that follows cannot
        # make it report a lost grant (it checks the account is active before each write)
        await repo.claim_disconnect(session, project, row.account_key)
    revoked = await _revoke_at_google(ciphertext, row)
    async with project_tx(session, project):
        if purge:
            deleted = await repo.counts_of(session, project, row.account_key)
            await repo.delete_account(session, project, row.account_key)
        else:
            deleted = Counts(0, 0)
            await repo.drop_secret(session, project, row.account_key)
    return _answer(revoked=revoked, counts=deleted, purge=purge)


def _answer(*, revoked: bool, counts: Counts, purge: bool) -> CalendarDisconnect:
    return CalendarDisconnect(
        revoked=revoked,
        n_events_deleted=counts.events if purge else 0,
        n_matches_deleted=counts.matches if purge else 0,
    )
