"""Password sign-in, step-up and sign-out: what a person does with a password.

Every failure of a password sign-in is one answer (401 ``login_failed``) at one cost: an unknown email,
a pending or disabled account and an account with no password all verify the dummy hash
(``passwords.verify_password(None, ...)``). The per-account counter is keyed on the normalised submitted
email whether or not an account has it, so a 429 never tells that one does; it counts failures only. The
per-address counter counts every attempt. A person who must use a passkey (``require_passkey``) and has
one gets 401 ``passkey_required`` after the password verified, so the timing is the wrong-password
timing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import accounts
from src.services.accounts import AccountRefusalError, audit, passwords, rate_limits, sessions
from src.services.accounts.credentials import credential_tx


if TYPE_CHECKING:
    import uuid

    from src.domain.account_records import SessionRecord, UserRecord
    from src.schemas.curation.admin_settings import SignInSettings
    from src.services.accounts.sessions import IssuedSession


@dataclass(frozen=True, slots=True)
class SignedIn:
    """A person just signed in and the session it made."""

    user: UserRecord
    passkeys: int
    issued: IssuedSession


async def _record_failed(
    context: audit.AuditContext, subject: UserRecord | None, reason: str
) -> None:
    await audit.record(
        'sign_in_failed',
        'refused',
        context,
        subject_user_key=None if subject is None else subject.user_key,
        detail={'method': 'password', 'reason': reason},
    )


async def sign_in_with_password(
    email: str,
    password: str,
    context: audit.AuditContext,
    sign_in: SignInSettings,
    replaces: SessionRecord | None = None,
) -> SignedIn:
    """Check an email and password; 401 ``login_failed`` for every failure, else a new session that
    replaces the one the request presented (``replaces``). ``sign_in`` is the server setting the route read."""
    wanted = email.strip()
    if not sign_in.password_sign_in:
        raise AccountRefusalError(401, 'login_failed')
    account = rate_limits.account_key(wanted)
    address = rate_limits.address_key(context.ip)
    await rate_limits.count('sign_in_requests', address, context=context)
    await rate_limits.ensure_room('sign_in_failed_address', address, context=context)
    await rate_limits.ensure_room('sign_in_account', account, context=context)
    async with credential_tx('sign-in lookup') as session:
        user = await accounts.user_by_email(session, wanted)
        passkeys = 0 if user is None else await accounts.count_passkeys(session, user.user_key)
    stored = user.password_hash if user is not None and user.state == 'active' else None
    ok, rehash = await passwords.verify_password(stored, password)
    if not ok or user is None:
        await rate_limits.record_failure('sign_in_account', account)
        await rate_limits.record_failure('sign_in_failed_address', address)
        await _record_failed(context, user, 'login_failed')
        raise AccountRefusalError(401, 'login_failed')
    if user.require_passkey and passkeys:
        await _record_failed(context, user, 'passkey_required')
        raise AccountRefusalError(401, 'passkey_required')
    now = sessions.utc_now()
    async with credential_tx('sign-in') as session:
        if rehash is not None:
            await accounts.store_rehash(session, user.user_key, rehash)
        await accounts.mark_signed_in(session, user.user_key, now)
        issued = await sessions.issue(
            session,
            user_key=user.user_key,
            auth_method='password',
            now=now,
            ip=context.ip,
            user_agent=context.user_agent,
            replaces=replaces,
        )
        await audit.record_in(
            session,
            'sign_in',
            'ok',
            _acted(context, user.user_key, issued.session_id),
            subject_user_key=user.user_key,
            detail={'method': 'password'},
        )
    await rate_limits.clear('sign_in_account', account)
    return SignedIn(user, passkeys, issued)


def _acted(context: audit.AuditContext, user_key: int, session_id: uuid.UUID) -> audit.AuditContext:
    return audit.AuditContext(
        ip=context.ip,
        user_agent=context.user_agent,
        actor_user_key=user_key,
        session_id=session_id,
    )


async def reauth_with_password(
    old: SessionRecord, password: str, context: audit.AuditContext
) -> IssuedSession:
    """Confirm the signed-in person's password: a new token and a fresh step-up window."""
    key = str(old.user_key)
    await rate_limits.ensure_room('step_up_person', key, context=context)
    async with credential_tx('reauth lookup') as session:
        user = await accounts.user_by_key(session, old.user_key)
    stored = user.password_hash if user is not None and user.state == 'active' else None
    ok, rehash = await passwords.verify_password(stored, password)
    if not ok or user is None:
        await rate_limits.record_failure('step_up_person', key)
        await audit.record(
            'reauth',
            'refused',
            _acted(context, old.user_key, old.id),
            subject_user_key=old.user_key,
            detail={'method': 'password'},
        )
        raise AccountRefusalError(401, 'login_failed')
    now = sessions.utc_now()
    async with credential_tx('reauth') as session:
        if rehash is not None:
            await accounts.store_rehash(session, old.user_key, rehash)
        issued = await sessions.rotate(
            session, old, now=now, ip=context.ip, user_agent=context.user_agent, confirmed=True
        )
        await audit.record_in(
            session,
            'reauth',
            'ok',
            _acted(context, old.user_key, issued.session_id),
            subject_user_key=old.user_key,
            detail={'method': 'password'},
        )
    await rate_limits.clear('step_up_person', key)
    return issued


async def sign_out(old: SessionRecord, context: audit.AuditContext) -> None:
    """End the session in the cookie."""
    now = sessions.utc_now()
    async with credential_tx('sign-out') as session:
        await sessions.revoke(session, old.session_key, 'sign_out', now)
        await audit.record_in(
            session,
            'sign_out',
            'ok',
            _acted(context, old.user_key, old.id),
            subject_user_key=old.user_key,
            detail={},
        )
