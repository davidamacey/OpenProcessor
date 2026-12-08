"""The statements of single sign-on: the flow rows of a provider round trip and the link to a provider account.

Every function takes a session already inside a transaction and never commits; they run under the system
actor (``src.services.accounts.credentials.credential_tx``) because a callback arrives before anyone is
known. A flow is found by the SHA-256 of its state (``uq_auth_flows_token_sha256``, statement A9) and claimed
by one ``UPDATE ... RETURNING`` that also checks the browser binding, so of two callbacks with one state at
once exactly one wins. A person is found by (issuer, subject) through ``uq_users_oidc`` (statement A11, in
``src.db.repos.accounts.user_by_oidc``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import insert, select, update

from src.db.models.accounts import AuthFlow, Passkey, User, UserSession
from src.db.repos.deployment_counters import bump_accounts_revision
from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import datetime as dt
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

OIDC_KINDS = ('oidc_sign_in', 'oidc_reauth')


@dataclass(frozen=True, slots=True)
class OidcFlow:
    """A provider round trip just claimed by its callback."""

    id: uuid.UUID
    kind: str
    nonce: str | None
    code_verifier: str | None
    return_to: str | None
    user_key: int | None
    session_key: int | None
    created_at: dt.datetime


async def insert_flow(
    session: AsyncSession,
    *,
    kind: str,
    token_sha256: bytes,
    browser_sha256: bytes,
    nonce: str,
    code_verifier: str,
    return_to: str,
    user_key: int | None,
    session_key: int | None,
    now: dt.datetime,
    expires_at: dt.datetime,
) -> uuid.UUID:
    result = await session.execute(
        insert(AuthFlow)
        .values(
            kind=kind,
            token_sha256=token_sha256,
            browser_sha256=browser_sha256,
            nonce=nonce,
            code_verifier=code_verifier,
            return_to=return_to,
            user_key=user_key,
            session_key=session_key,
            created_at=now,
            expires_at=expires_at,
        )
        .returning(AuthFlow.id)
    )
    return result.scalar_one()


async def claim_flow(
    session: AsyncSession, *, token_sha256: bytes, browser_sha256: bytes, now: dt.datetime
) -> OidcFlow | None:
    """Use a provider flow once: the state's hash, the browser's hash, an unused row and an unexpired one
    must all match in this one statement. ``None`` when any does not (the flow is left as it was)."""
    result = await session.execute(
        update(AuthFlow)
        .where(
            AuthFlow.token_sha256 == token_sha256,
            AuthFlow.browser_sha256 == browser_sha256,
            AuthFlow.kind.in_(OIDC_KINDS),
            AuthFlow.used_at.is_(None),
            AuthFlow.expires_at > now,
        )
        .values(used_at=now)
        .returning(
            AuthFlow.id,
            AuthFlow.kind,
            AuthFlow.nonce,
            AuthFlow.code_verifier,
            AuthFlow.return_to,
            AuthFlow.user_key,
            AuthFlow.session_key,
            AuthFlow.created_at,
        )
    )
    row = result.one_or_none()
    return None if row is None else OidcFlow(**row._mapping)


async def linked_subject(session: AsyncSession, user_key: int) -> tuple[str, str] | None:
    """The provider account (issuer, subject) a person is linked to, if any."""
    row = (
        await session.execute(
            select(User.oidc_issuer, User.oidc_subject).where(User.user_key == user_key)
        )
    ).one_or_none()
    if row is None or row.oidc_issuer is None or row.oidc_subject is None:
        return None
    return row.oidc_issuer, row.oidc_subject


async def quota_of(session: AsyncSession, user_key: int) -> int | None:
    """A person's storage limit in bytes (``None``: no limit)."""
    result = await session.execute(select(User.quota_bytes).where(User.user_key == user_key))
    return result.scalar_one_or_none()


async def link_pending(
    session: AsyncSession, user_key: int, issuer: str, subject: str, now: dt.datetime
) -> bool:
    """Link a provider account to a person who was added and has never set up a way to sign in, and
    make them active: one conditional ``UPDATE`` (a pending member, not the owner, not an administrator, no
    password, no passkey, no provider account yet). Whether a row changed."""
    has_passkey = select(Passkey.passkey_key).where(Passkey.user_key == user_key).exists()
    result: Any = await session.execute(
        update(User)
        .where(
            User.user_key == user_key,
            User.state == 'pending',
            User.is_owner.is_(False),
            User.role == 'user',
            User.password_hash.is_(None),
            User.oidc_subject.is_(None),
            ~has_passkey,
        )
        .values(oidc_issuer=issuer, oidc_subject=subject, state='active', updated_at=now)
    )
    linked = rows_affected(result) == 1
    if linked:
        await bump_accounts_revision(session)
    return linked


async def set_session_issuer(session: AsyncSession, session_key: int, issuer: str) -> None:
    """Record which provider made a session (``user_sessions.oidc_issuer``)."""
    await session.execute(
        update(UserSession).where(UserSession.session_key == session_key).values(oidc_issuer=issuer)
    )
