"""Setup links: how a person gets their first way to sign in, and how an administrator resets one.

A link is 32 random bytes in the address (``secrets.token_urlsafe(32)``); ``auth_flows`` holds its
SHA-256, its person, and 72 hours. Making a link for a person supersedes their earlier unused ones.
Redeeming is one ``UPDATE ... WHERE used_at IS NULL AND expires_at > now() RETURNING`` (of two concurrent
redemptions one wins). Redeeming a link for a person who already has a way to sign in is a reset: every
session of theirs is revoked and the audit row says so. The link of the install owner is made on the
server's terminal only; the admin route refuses it (``owner_protected``, L-ADM).
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from sqlalchemy.exc import IntegrityError

from src.config.accounts import account_settings
from src.db.repos import accounts
from src.domain.access import SETUP_LINK_TTL
from src.services.accounts import AccountRefusalError, audit, passwords, rate_limits, sessions
from src.services.accounts.credentials import credential_tx
from src.services.sharing.email.outbox import enqueue


if TYPE_CHECKING:
    import datetime as dt

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.account_records import SetupLink, UserRecord
    from src.services.accounts.sessions import IssuedSession

Channel = Literal['admin', 'email']
CHANNELS: Final[tuple[Channel, ...]] = ('admin', 'email')
SETUP_STATES: Final = frozenset({'pending', 'active'})
"""A link serves a person waiting to set up, or an active one whose way to sign in is being reset."""


@dataclass(frozen=True, slots=True)
class IssuedLink:
    """A link just made: the token is shown once and never stored."""

    token: str
    expires_at: dt.datetime
    superseded: int
    queued: bool = False
    """``True`` when the link went into the email outbox (channel ``email``); the answer to the administrator then
    says so and never holds the link."""


@dataclass(frozen=True, slots=True)
class SetupResult:
    """A completed setup: the person and the session it signed them into."""

    user: UserRecord
    passkeys: int
    issued: IssuedSession
    reset: bool


def token_digest(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


async def issue(
    session: AsyncSession,
    *,
    user_key: int,
    context: audit.AuditContext,
    now: dt.datetime,
    channel: Channel = 'admin',
    reset: bool = False,
) -> IssuedLink:
    """Make a link for a person in the caller's transaction; their earlier unused links end.

    ``channel`` ``admin`` hands the link to the caller (the administrator copies it). ``email`` writes it into the
    outbox for the person in this same transaction (kind ``account_link``, ``reset`` says which words): it is held
    there until the tick sends it and is then emptied; nothing but ``queued`` is answered. With no mail account or
    public address nothing is written and ``queued`` is ``False``."""
    token = secrets.token_urlsafe(32)
    superseded = await accounts.supersede_setup_flows(session, user_key, now)
    expires_at = now + SETUP_LINK_TTL
    await accounts.insert_setup_flow(
        session,
        user_key=user_key,
        token_sha256=token_digest(token),
        now=now,
        expires_at=expires_at,
    )
    await audit.record_in(
        session,
        'setup_link_issued',
        'ok',
        context,
        subject_user_key=user_key,
        detail={'superseded': superseded},
    )
    queued = False
    if channel == 'email':
        queued = await _queue(session, user_key, token, reset=reset)
    return IssuedLink(token, expires_at, superseded, queued)


async def _queue(session: AsyncSession, user_key: int, token: str, *, reset: bool) -> bool:
    public = account_settings().public_origin
    if public is None:
        return False
    return await enqueue(
        session,
        user_key,
        'account_link',
        {'url': f'{public}/setup/{token}', 'reset': reset},
        f'account_link:{user_key}:{token_digest(token).hex()[:24]}',
    )


class OwnerAlreadySetUpError(Exception):
    """The install owner has already set up; their way back is a reset link made for their email."""


async def issue_from_terminal(email: str | None) -> tuple[UserRecord, IssuedLink] | None:
    """A new link for the owner (no ``email``) or for the person with that email, made on the server's
    terminal: the one way to the install owner's first link (the admin route refuses the owner). ``None``
    when no such person exists; 403 ``user_not_active`` for one who is disabled or being deleted. An earlier
    unused link of theirs stops working. Without an ``email`` the owner must still be waiting to set up:
    one who has set up gets ``OwnerAlreadySetUpError`` and no link (a lost password is ``reset-link EMAIL``)."""
    async with credential_tx('terminal setup link') as session:
        user = (
            await accounts.owner_user(session)
            if email is None
            else await accounts.user_by_email(session, email.strip())
        )
        if user is None:
            return None
        if user.state not in SETUP_STATES:
            raise AccountRefusalError(403, 'user_not_active')
        if email is None and user.state != 'pending':
            raise OwnerAlreadySetUpError
        link = await issue(
            session, user_key=user.user_key, context=audit.AuditContext(), now=sessions.utc_now()
        )
        return user, link


def _invalid() -> AccountRefusalError:
    return AccountRefusalError(404, 'setup_link_invalid')


async def read(token: str, context: audit.AuditContext) -> SetupLink:
    """The live link of a token, or 404 ``setup_link_invalid``; only unknown, expired or used tokens
    count against the address, so people sharing one address can all redeem valid links."""
    address = rate_limits.address_key(context.ip)
    await rate_limits.ensure_room('setup_link_address', address, context=context)
    async with credential_tx('setup link read') as session:
        link = await accounts.setup_link_by_token(session, token_digest(token), sessions.utc_now())
    if link is None:
        await rate_limits.record_failure('setup_link_address', address)
        raise _invalid()
    if link.user.state not in SETUP_STATES:
        raise AccountRefusalError(403, 'user_not_active')
    return link


def require_email(user: UserRecord, email: str | None) -> None:
    """Refuse a redemption that would leave the person without an email: a lost password or passkey is
    recovered with a setup link made for an email (``user reset-link EMAIL``), so the owner, whose account
    starts without one, must give it here."""
    if user.email is None and email is None:
        raise AccountRefusalError(422, 'email_required')


async def complete_with_password(
    token: str,
    password: str,
    *,
    display_name: str | None,
    email: str | None,
    context: audit.AuditContext,
) -> SetupResult:
    """Redeem a link by choosing a password: sign the person in with a new session.

    The password is checked and hashed before the link is spent, so a refused password does not use
    the link up; the redemption, the password, the activation and the session are one transaction.
    """
    link = await read(token, context)
    user = link.user
    if user.require_passkey:
        raise AccountRefusalError(403, 'passkey_required')
    require_email(user, email)
    chosen = passwords.check_policy(password)
    hashed = await passwords.hash_password(chosen)
    now = sessions.utc_now()
    try:
        async with credential_tx('setup link redeem') as session:
            redeemed = await accounts.redeem_setup_flow(session, token_digest(token), now)
            if redeemed != user.user_key:
                raise _invalid()
            result = await finish(
                session,
                user,
                context,
                now,
                method='password',
                hashed=hashed,
                display_name=display_name,
                email=email,
            )
    except IntegrityError:
        raise AccountRefusalError(409, 'email_taken') from None
    return result


async def finish(
    session: AsyncSession,
    user: UserRecord,
    context: audit.AuditContext,
    now: dt.datetime,
    *,
    method: str,
    hashed: str | None = None,
    display_name: str | None = None,
    email: str | None = None,
) -> SetupResult:
    """What every redemption does once the link is spent, in the caller's transaction: end the sessions
    of a person being reset, store the password and profile when ``hashed`` is given (a passkey setup
    adds its own credential), activate, mark the sign-in, make the session and write the audit rows.
    ``passkeys`` of the result counts the passkeys the person had before this redemption."""
    passkeys = await accounts.count_passkeys(session, user.user_key)
    had_way_in = user.password_hash is not None or passkeys > 0
    revoked = 0
    if had_way_in:
        revoked = await accounts.revoke_user_sessions(session, user.user_key, 'revoked', now)
    if hashed is not None:
        await accounts.set_password(session, user.user_key, hashed, now)
    await accounts.set_profile(
        session, user.user_key, display_name, email if user.email is None else None
    )
    first = user.state == 'pending'
    if first:
        await accounts.activate(session, user.user_key, now)
    await accounts.mark_signed_in(session, user.user_key, now)
    issued = await sessions.issue(
        session,
        user_key=user.user_key,
        auth_method='setup',
        now=now,
        ip=context.ip,
        user_agent=context.user_agent,
    )
    acted = audit.AuditContext(
        ip=context.ip,
        user_agent=context.user_agent,
        actor_user_key=user.user_key,
        session_id=issued.session_id,
    )
    detail = {'method': method, 'reset': had_way_in, 'sessions_revoked': revoked}
    await audit.record_in(
        session, 'setup_completed', 'ok', acted, subject_user_key=user.user_key, detail=detail
    )
    if first and user.is_owner:
        await audit.record_in(
            session, 'owner_setup', 'ok', acted, subject_user_key=user.user_key, detail={}
        )
    fresh = await accounts.user_by_key(session, user.user_key)
    if fresh is None:
        raise _invalid()
    return SetupResult(fresh, passkeys, issued, had_way_in)
