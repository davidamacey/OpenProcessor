"""The statements of sign-in: people, sessions, keys, setup links, passkeys and their ceremonies (chapter 13,
statements A1, A2, A8, A9, A11, A14).

Every function takes a session already inside a transaction and never commits. They run under the
system actor (``src.services.accounts.credentials``): a lookup happens before anyone is known. A
session is found by the SHA-256 of its token and a key by the SHA-256 of its secret, through the
unique index of that column; a person by ``lower(email)`` through ``uq_users_email``. The two
throttled writes (``last_seen_at``, ``last_used_at``) are conditional updates: the database decides
whether the interval has passed, so two processes never both write.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import and_, delete, func, insert, select, text, tuple_, update

from src.db.models.accounts import ApiKey, AuthFlow, Passkey, User, UserSession, UserSourceRoot
from src.db.repos.deployment_counters import bump_accounts_revision
from src.db.rowcount import rows_affected
from src.domain.account_records import (
    FlowRecord,
    KeyRecord,
    PasskeyRecord,
    PersonRow,
    SessionRecord,
    SessionRow,
    SetupLink,
    SignInWays,
    UserRecord,
)


if TYPE_CHECKING:
    import datetime as dt

    from sqlalchemy import ColumnExpressionArgument
    from sqlalchemy.ext.asyncio import AsyncSession

PRUNE_BATCH = 5000
"""Rows one pruning statement removes; the task repeats until none is left."""


_USER_COLUMNS = (
    User.user_key,
    User.id,
    User.email,
    User.display_name,
    User.role,
    User.is_owner,
    User.state,
    User.password_hash,
    User.password_changed_at,
    User.pin_hash,
    User.require_passkey,
    User.created_at,
    User.last_sign_in_at,
)


async def _user(session: AsyncSession, where: ColumnExpressionArgument[bool]) -> UserRecord | None:
    row = (await session.execute(select(*_USER_COLUMNS).where(where))).one_or_none()
    return None if row is None else UserRecord(**row._mapping)


async def user_by_email(session: AsyncSession, email: str) -> UserRecord | None:
    """A person by email, case-insensitively (A11). ``op_user_key_by_email`` reads ``uq_users_email`` on
    ``lower(email)`` past the row policy, which a ``lower()`` condition cannot use; it answers the system actor
    only, as every caller of this lookup is (a sign-in before anyone is known)."""
    return await _user(session, User.user_key == func.op_user_key_by_email(email))


async def user_by_key(session: AsyncSession, user_key: int) -> UserRecord | None:
    return await _user(session, User.user_key == user_key)


async def user_by_oidc(session: AsyncSession, issuer: str, subject: str) -> UserRecord | None:
    """A person by their provider account (A11, ``uq_users_oidc`` on issuer and subject)."""
    return await _user(session, and_(User.oidc_issuer == issuer, User.oidc_subject == subject))


async def owner_user(session: AsyncSession) -> UserRecord | None:
    """The install owner (``uq_users_owner``); ``None`` when there is no owner row."""
    return await _user(session, User.is_owner)


async def owner_state(session: AsyncSession) -> str | None:
    """The install owner's state (``uq_users_owner``); ``None`` when there is no owner row."""
    result = await session.execute(select(User.state).where(User.is_owner))
    return result.scalar_one_or_none()


async def count_passkeys(session: AsyncSession, user_key: int) -> int:
    """How many passkeys a person has (A8, ``ix_passkeys_user``)."""
    result = await session.execute(
        select(func.count()).select_from(Passkey).where(Passkey.user_key == user_key)
    )
    return int(result.scalar_one())


async def mark_signed_in(session: AsyncSession, user_key: int, now: dt.datetime) -> None:
    await session.execute(
        update(User).where(User.user_key == user_key).values(last_sign_in_at=now, updated_at=now)
    )


async def set_password(
    session: AsyncSession, user_key: int, password_hash: str, now: dt.datetime
) -> None:
    """Store a hash (a new password, or a rehash after a sign-in with old parameters)."""
    await session.execute(
        update(User)
        .where(User.user_key == user_key)
        .values(password_hash=password_hash, password_changed_at=now, updated_at=now)
    )


async def store_rehash(session: AsyncSession, user_key: int, password_hash: str) -> None:
    """Replace a hash made with old parameters; the password itself did not change."""
    await session.execute(
        update(User).where(User.user_key == user_key).values(password_hash=password_hash)
    )


async def activate(session: AsyncSession, user_key: int, now: dt.datetime) -> bool:
    """``pending`` to ``active``; whether a row changed."""
    result = await session.execute(
        update(User)
        .where(User.user_key == user_key, User.state == 'pending')
        .values(state='active', updated_at=now)
    )
    changed = rows_affected(result) == 1
    if changed:
        await bump_accounts_revision(session)
    return changed


async def oidc_linked(session: AsyncSession, user_key: int) -> bool:
    """Whether the person signs in through a provider account."""
    result = await session.execute(
        select(User.oidc_subject.is_not(None)).where(User.user_key == user_key)
    )
    return bool(result.scalar_one_or_none())


async def set_profile(
    session: AsyncSession, user_key: int, display_name: str | None, email: str | None
) -> None:
    """Name and email chosen at setup (only the values given)."""
    values: dict[str, object] = {}
    if display_name is not None:
        values['display_name'] = display_name
    if email is not None:
        values['email'] = email
    if values:
        await session.execute(update(User).where(User.user_key == user_key).values(**values))


# --- sessions ------------------------------------------------------------------------------

_SESSION_COLUMNS = (
    UserSession.session_key,
    UserSession.id,
    UserSession.user_key,
    UserSession.auth_method,
    UserSession.created_at,
    UserSession.last_seen_at,
    UserSession.idle_expires_at,
    UserSession.expires_at,
    UserSession.reauth_at,
    UserSession.elevated_at,
    UserSession.elevated_until,
    UserSession.revoked_at,
    User.id.label('user_id'),
    User.role,
    User.is_owner,
    User.state,
)


async def session_by_token(session: AsyncSession, token_sha256: bytes) -> SessionRecord | None:
    """A session and its person by the token's hash (A1, ``user_sessions.token_sha256``)."""
    row = (
        await session.execute(
            select(*_SESSION_COLUMNS)
            .join(User, User.user_key == UserSession.user_key)
            .where(UserSession.token_sha256 == token_sha256)
        )
    ).one_or_none()
    return None if row is None else SessionRecord(**row._mapping)


async def session_by_key(session: AsyncSession, session_key: int) -> SessionRecord | None:
    """A session and its person by its key (a provider flow keeps the key of the session it confirms)."""
    row = (
        await session.execute(
            select(*_SESSION_COLUMNS)
            .join(User, User.user_key == UserSession.user_key)
            .where(UserSession.session_key == session_key)
        )
    ).one_or_none()
    return None if row is None else SessionRecord(**row._mapping)


async def insert_session(
    session: AsyncSession,
    *,
    user_key: int,
    token_sha256: bytes,
    auth_method: str,
    now: dt.datetime,
    idle_expires_at: dt.datetime,
    expires_at: dt.datetime,
    ip: str | None,
    user_agent: str,
    reauth_at: dt.datetime | None = None,
    elevated_at: dt.datetime | None = None,
    elevated_until: dt.datetime | None = None,
) -> tuple[int, uuid.UUID]:
    """Make a session. ``reauth_at`` is ``now`` unless given: a sign-in is itself a confirmation of who
    they are. A rotation passes the old session's elevation on."""
    result = await session.execute(
        insert(UserSession)
        .values(
            user_key=user_key,
            token_sha256=token_sha256,
            auth_method=auth_method,
            created_at=now,
            last_seen_at=now,
            idle_expires_at=idle_expires_at,
            expires_at=expires_at,
            reauth_at=now if reauth_at is None else reauth_at,
            elevated_at=elevated_at,
            elevated_until=elevated_until,
            ip=ip,
            user_agent=user_agent,
        )
        .returning(UserSession.session_key, UserSession.id)
    )
    row = result.one()
    return int(row[0]), row[1]


async def touch_session(
    session: AsyncSession,
    session_key: int,
    *,
    now: dt.datetime,
    older_than: dt.datetime,
    idle_expires_at: dt.datetime,
) -> bool:
    """Write ``last_seen_at`` and the new idle expiry when the last write is older than the interval.
    The condition is the throttle: two workers never both write."""
    result = await session.execute(
        update(UserSession)
        .where(
            UserSession.session_key == session_key,
            UserSession.revoked_at.is_(None),
            UserSession.last_seen_at < older_than,
        )
        .values(last_seen_at=now, idle_expires_at=idle_expires_at)
    )
    return rows_affected(result) == 1


async def revoke_session(
    session: AsyncSession, session_key: int, reason: str, now: dt.datetime
) -> bool:
    """End one session; whether it was still live."""
    result = await session.execute(
        update(UserSession)
        .where(UserSession.session_key == session_key, UserSession.revoked_at.is_(None))
        .values(revoked_at=now, revoked_reason=reason)
    )
    return rows_affected(result) == 1


async def revoke_user_sessions(
    session: AsyncSession,
    user_key: int,
    reason: str,
    now: dt.datetime,
    *,
    except_session_key: int | None = None,
) -> int:
    """End every live session of a person (``ix_user_sessions_user_seen``: user, live), except one."""
    stmt = (
        update(UserSession)
        .where(UserSession.user_key == user_key, UserSession.revoked_at.is_(None))
        .values(revoked_at=now, revoked_reason=reason)
    )
    if except_session_key is not None:
        stmt = stmt.where(UserSession.session_key != except_session_key)
    result = await session.execute(stmt)
    return rows_affected(result)


async def sessions_page(
    session: AsyncSession,
    user_key: int,
    *,
    now: dt.datetime,
    after: tuple[dt.datetime, int] | None,
    limit: int,
) -> list[SessionRow]:
    """A person's live sessions, most recently seen first (A5, ``ix_user_sessions_user_seen``: user, last seen
    desc, key desc, live). ``after`` is the (last seen, key) of the last row of the page before; one row past
    ``limit`` is read so the caller knows whether a next page exists."""
    stmt = (
        select(
            UserSession.session_key,
            UserSession.id,
            UserSession.auth_method,
            UserSession.created_at,
            UserSession.last_seen_at,
            UserSession.expires_at,
            func.host(UserSession.ip).label('ip'),
            UserSession.user_agent,
        )
        .where(
            UserSession.user_key == user_key,
            UserSession.revoked_at.is_(None),
            UserSession.expires_at > now,
            UserSession.idle_expires_at > now,
        )
        .order_by(UserSession.last_seen_at.desc(), UserSession.session_key.desc())
        .limit(limit + 1)
    )
    if after is not None:
        stmt = stmt.where(
            tuple_(UserSession.last_seen_at, UserSession.session_key) < tuple_(*after)
        )
    return [SessionRow(**row._mapping) for row in (await session.execute(stmt)).all()]


async def live_session_key(
    session: AsyncSession, user_key: int, public_id: uuid.UUID
) -> int | None:
    """The key of a person's own live session by its public id (``user_sessions.id`` unique); ``None`` when it is
    another person's, unknown or already ended."""
    result = await session.execute(
        select(UserSession.session_key).where(
            UserSession.id == public_id,
            UserSession.user_key == user_key,
            UserSession.revoked_at.is_(None),
        )
    )
    return result.scalar_one_or_none()


async def end_elevation(session: AsyncSession, session_key: int) -> None:
    """Close the locked folder on a session (a password change ends it)."""
    await session.execute(
        update(UserSession)
        .where(UserSession.session_key == session_key)
        .values(elevated_at=None, elevated_until=None)
    )


# --- API keys ------------------------------------------------------------------------------


async def key_by_secret(session: AsyncSession, secret_sha256: bytes) -> KeyRecord | None:
    """A key and its person by the secret's hash (A2, ``api_keys.secret_sha256``)."""
    row = (
        await session.execute(
            select(
                ApiKey.key_key,
                ApiKey.id,
                ApiKey.kind,
                ApiKey.service_name,
                ApiKey.project_id,
                ApiKey.scopes,
                ApiKey.last_used_at,
                ApiKey.expires_at,
                ApiKey.revoked_at,
                User.user_key,
                User.id.label('user_id'),
                User.role,
                User.is_owner,
                User.state,
            )
            .outerjoin(User, User.user_key == ApiKey.user_key)
            .where(ApiKey.secret_sha256 == secret_sha256)
        )
    ).one_or_none()
    return None if row is None else KeyRecord(**row._mapping)


async def touch_key(
    session: AsyncSession, key_key: int, *, now: dt.datetime, older_than: dt.datetime
) -> bool:
    """Write ``last_used_at`` when the last write is older than the interval (conditional update)."""
    result = await session.execute(
        update(ApiKey)
        .where(
            ApiKey.key_key == key_key,
            (ApiKey.last_used_at.is_(None)) | (ApiKey.last_used_at < older_than),
        )
        .values(last_used_at=now)
    )
    return rows_affected(result) == 1


# --- setup links ---------------------------------------------------------------------------


async def insert_setup_flow(
    session: AsyncSession,
    *,
    user_key: int,
    token_sha256: bytes,
    now: dt.datetime,
    expires_at: dt.datetime,
) -> uuid.UUID:
    result = await session.execute(
        insert(AuthFlow)
        .values(
            kind='setup',
            token_sha256=token_sha256,
            user_key=user_key,
            created_at=now,
            expires_at=expires_at,
        )
        .returning(AuthFlow.id)
    )
    return result.scalar_one()


async def supersede_setup_flows(session: AsyncSession, user_key: int, now: dt.datetime) -> int:
    """Mark a person's earlier unused setup links used: a new link replaces them."""
    result = await session.execute(
        update(AuthFlow)
        .where(AuthFlow.kind == 'setup', AuthFlow.user_key == user_key, AuthFlow.used_at.is_(None))
        .values(used_at=now)
    )
    return rows_affected(result)


async def setup_link_by_token(
    session: AsyncSession, token_sha256: bytes, now: dt.datetime
) -> SetupLink | None:
    """The live setup link of a token hash (A9, ``auth_flows.token_sha256``) and its person."""
    row = (
        await session.execute(
            select(AuthFlow.id, AuthFlow.expires_at, AuthFlow.user_key).where(
                AuthFlow.token_sha256 == token_sha256,
                AuthFlow.kind == 'setup',
                AuthFlow.used_at.is_(None),
                AuthFlow.expires_at > now,
            )
        )
    ).one_or_none()
    if row is None:
        return None
    user = await user_by_key(session, row.user_key)
    return None if user is None else SetupLink(row.id, row.expires_at, user)


async def redeem_setup_flow(
    session: AsyncSession, token_sha256: bytes, now: dt.datetime
) -> int | None:
    """Use a setup link once: one ``UPDATE ... RETURNING``, so of two concurrent redemptions one
    wins. Answers the person's key, or ``None`` when the link is used, expired or unknown."""
    result = await session.execute(
        update(AuthFlow)
        .where(
            AuthFlow.token_sha256 == token_sha256,
            AuthFlow.kind == 'setup',
            AuthFlow.used_at.is_(None),
            AuthFlow.expires_at > now,
        )
        .values(used_at=now)
        .returning(AuthFlow.user_key)
    )
    return result.scalar_one_or_none()


# --- the admin's acts on a person ------------------------------------------------------------


async def insert_user(
    session: AsyncSession,
    *,
    email: str,
    display_name: str,
    role: str,
    state: str,
    quota_bytes: int | None,
    require_passkey: bool,
    oidc_issuer: str | None,
    oidc_subject: str | None,
    created_by_user_key: int | None,
    now: dt.datetime,
) -> UserRecord:
    """Add a person. An email already taken (``uq_users_email``, any case) raises ``IntegrityError``."""
    result = await session.execute(
        insert(User)
        .values(
            email=email,
            display_name=display_name,
            role=role,
            state=state,
            quota_bytes=quota_bytes,
            require_passkey=require_passkey,
            oidc_issuer=oidc_issuer,
            oidc_subject=oidc_subject,
            created_by_user_key=created_by_user_key,
            created_at=now,
            updated_at=now,
        )
        .returning(*_USER_COLUMNS)
    )
    return UserRecord(**result.one()._mapping)


async def set_role(session: AsyncSession, user_key: int, role: str, now: dt.datetime) -> None:
    await session.execute(
        update(User).where(User.user_key == user_key).values(role=role, updated_at=now)
    )
    await bump_accounts_revision(session)


async def set_quota(
    session: AsyncSession, user_key: int, quota_bytes: int | None, now: dt.datetime
) -> None:
    """``None`` removes the limit."""
    await session.execute(
        update(User)
        .where(User.user_key == user_key)
        .values(quota_bytes=quota_bytes, updated_at=now)
    )


async def set_user_state(
    session: AsyncSession,
    user_key: int,
    state: str,
    now: dt.datetime,
    disabled_at: dt.datetime | None,
) -> None:
    """One ``UPDATE`` of ``users.state`` (later chapters hang triggers on it) with the time it was disabled."""
    await session.execute(
        update(User)
        .where(User.user_key == user_key)
        .values(state=state, disabled_at=disabled_at, updated_at=now)
    )
    await bump_accounts_revision(session)


async def has_sign_in_method(session: AsyncSession, user_key: int) -> bool:
    """Whether a person ever set up a way to sign in: a password, a passkey or a linked provider account."""
    has_passkey = select(Passkey.passkey_key).where(Passkey.user_key == user_key).exists()
    result = await session.execute(
        select(
            User.password_hash.is_not(None) | User.oidc_subject.is_not(None) | has_passkey
        ).where(User.user_key == user_key)
    )
    return bool(result.scalar_one_or_none())


async def revoke_user_keys(session: AsyncSession, user_key: int, now: dt.datetime) -> int:
    """End every live key of a person, their own and their jobs' keys (the job keys carry the person's ``user_key``
    too, and a person who is disabled, being deleted or erased must hold no live key of any kind;
    ``ix_api_keys_user_live``). A service key has no person and is not touched."""
    result = await session.execute(
        update(ApiKey)
        .where(ApiKey.user_key == user_key, ApiKey.revoked_at.is_(None))
        .values(revoked_at=now)
    )
    ended = rows_affected(result)
    if ended:
        await bump_accounts_revision(session)
    return ended


# --- the administrator's list of people ------------------------------------------------------

_PERSON_COLUMNS = (
    User.user_key,
    User.id,
    User.email,
    User.display_name,
    User.role,
    User.is_owner,
    User.state,
    User.password_hash.is_not(None).label('has_password'),
    User.require_passkey,
    User.oidc_subject.is_not(None).label('oidc_linked'),
    User.quota_bytes,
    User.created_at,
    User.last_sign_in_at,
    User.disabled_at,
    User.delete_after,
)


async def people_page(
    session: AsyncSession,
    *,
    state: str | None,
    q: str | None,
    after: tuple[dt.datetime, int] | None,
    limit: int,
) -> list[PersonRow]:
    """People, newest first (A10, ``ix_users_created``, or ``ix_users_state_created`` for one ``state``); a
    tombstone shows only when asked for with ``state``. ``q`` matches part of a name or an email, case-insensitively. One row past ``limit`` is read."""
    stmt = (
        select(*_PERSON_COLUMNS)
        .order_by(User.created_at.desc(), User.user_key.desc())
        .limit(limit + 1)
    )
    stmt = (
        stmt.where(User.state == state)
        if state is not None
        else stmt.where(User.state != 'deleted')
    )
    if q:
        stmt = stmt.where(
            User.display_name.icontains(q, autoescape=True)
            | User.email.icontains(q, autoescape=True)
        )
    if after is not None:
        stmt = stmt.where(tuple_(User.created_at, User.user_key) < tuple_(*after))
    return [PersonRow(**row._mapping) for row in (await session.execute(stmt)).all()]


async def person_by_id(session: AsyncSession, public_id: uuid.UUID) -> PersonRow | None:
    """One person by their public id (``users.id`` unique)."""
    row = (
        await session.execute(select(*_PERSON_COLUMNS).where(User.id == public_id))
    ).one_or_none()
    return None if row is None else PersonRow(**row._mapping)


async def user_key_of(session: AsyncSession, public_id: uuid.UUID) -> int | None:
    """The key of the person with this public id (``users.id`` is unique), or ``None``."""
    stmt = select(User.user_key).where(User.id == public_id)
    return (await session.execute(stmt)).scalar_one_or_none()


async def passkey_counts(session: AsyncSession, user_keys: list[int]) -> dict[int, int]:
    """Passkeys per person for a page of people (A8, ``ix_passkeys_user``)."""
    result = await session.execute(
        select(Passkey.user_key, func.count())
        .where(Passkey.user_key.in_(user_keys))
        .group_by(Passkey.user_key)
    )
    return {int(key): int(count) for key, count in result.all()}


async def set_display_name(
    session: AsyncSession, user_key: int, display_name: str, now: dt.datetime
) -> None:
    await session.execute(
        update(User)
        .where(User.user_key == user_key)
        .values(display_name=display_name, updated_at=now)
    )


async def set_require_passkey(
    session: AsyncSession, user_key: int, required: bool, now: dt.datetime
) -> None:
    await session.execute(
        update(User)
        .where(User.user_key == user_key)
        .values(require_passkey=required, updated_at=now)
    )


# --- deleting a person ------------------------------------------------------------------------


async def schedule_deletion(
    session: AsyncSession, user_key: int, now: dt.datetime, delete_after: dt.datetime
) -> None:
    """One ``UPDATE``: state ``deleting`` and the day it is carried out."""
    await session.execute(
        update(User)
        .where(User.user_key == user_key)
        .values(state='deleting', delete_after=delete_after, updated_at=now)
    )
    await bump_accounts_revision(session)


async def cancel_deletion(
    session: AsyncSession, user_key: int, state: str, now: dt.datetime
) -> None:
    """One ``UPDATE`` back to ``state`` with no delete day."""
    await session.execute(
        update(User)
        .where(User.user_key == user_key)
        .values(state=state, delete_after=None, updated_at=now)
    )
    await bump_accounts_revision(session)


async def people_due_for_deletion(
    session: AsyncSession, now: dt.datetime, limit: int
) -> list[tuple[int, uuid.UUID]]:
    """``(user_key, id)`` of people whose grace has ended, longest overdue first (A15, ``ix_users_delete_after``)."""
    result = await session.execute(
        select(User.user_key, User.id)
        .where(User.state == 'deleting', User.delete_after <= now)
        .order_by(User.delete_after)
        .limit(limit)
    )
    return [(int(key), public_id) for key, public_id in result.all()]


async def tombstone_user(session: AsyncSession, user_key: int, now: dt.datetime) -> bool:
    """The one ``UPDATE`` that makes a person a tombstone: state ``deleted`` and email, name, hashes and
    provider subject cleared together (the table's check holds them to it). The row stays so every claim,
    job and audit row that names the person stays valid. Whether a row changed."""
    result = await session.execute(
        update(User)
        .where(User.user_key == user_key, User.state == 'deleting')
        .values(
            state='deleted',
            deleted_at=now,
            updated_at=now,
            email=None,
            display_name='',
            password_hash=None,
            pin_hash=None,
            oidc_issuer=None,
            oidc_subject=None,
            require_passkey=False,
        )
    )
    changed = rows_affected(result) == 1
    if changed:
        await bump_accounts_revision(session)
    return changed


# --- passkeys and passkey flows (statements A8 and A9) -------------------------------------


_PASSKEY_COLUMNS = (
    Passkey.passkey_key,
    Passkey.id,
    Passkey.user_key,
    Passkey.credential_id,
    Passkey.public_key,
    Passkey.sign_count,
    Passkey.transports,
    Passkey.aaguid,
    Passkey.backup_eligible,
    Passkey.backed_up,
    Passkey.name,
    Passkey.created_at,
    Passkey.last_used_at,
)


def _passkey(row: Any) -> PasskeyRecord:
    return PasskeyRecord(**row._mapping)


async def passkey_page(
    session: AsyncSession,
    user_key: int,
    *,
    limit: int,
    after: tuple[dt.datetime, int] | None,
) -> list[PasskeyRecord]:
    """A person's passkeys, oldest first, keyset by (``created_at``, ``passkey_key``) (A8,
    ``ix_passkeys_user``)."""
    stmt = select(*_PASSKEY_COLUMNS).where(Passkey.user_key == user_key)
    if after is not None:
        stmt = stmt.where(tuple_(Passkey.created_at, Passkey.passkey_key) > tuple_(*after))
    rows = await session.execute(
        stmt.order_by(Passkey.created_at, Passkey.passkey_key).limit(limit)
    )
    return [_passkey(row) for row in rows]


async def passkey_descriptors(
    session: AsyncSession, user_key: int, *, limit: int
) -> list[tuple[bytes, list[str]]]:
    """The credential ids and transports of a person's passkeys, what a ceremony excludes or allows
    (A8, ``ix_passkeys_user``)."""
    rows = await session.execute(
        select(Passkey.credential_id, Passkey.transports)
        .where(Passkey.user_key == user_key)
        .order_by(Passkey.created_at, Passkey.passkey_key)
        .limit(limit)
    )
    return [(row.credential_id, list(row.transports)) for row in rows]


async def passkey_by_credential_id(
    session: AsyncSession, credential_id: bytes
) -> PasskeyRecord | None:
    """A passkey by the id the authenticator answered with (A8, ``uq_passkeys_credential_id``)."""
    row = (
        await session.execute(
            select(*_PASSKEY_COLUMNS).where(Passkey.credential_id == credential_id)
        )
    ).one_or_none()
    return None if row is None else _passkey(row)


async def passkey_of_user(
    session: AsyncSession, user_key: int, passkey_id: uuid.UUID
) -> PasskeyRecord | None:
    """One of a person's passkeys by its public id (``uq_passkeys_id``); another person's is not found."""
    row = (
        await session.execute(
            select(*_PASSKEY_COLUMNS).where(Passkey.id == passkey_id, Passkey.user_key == user_key)
        )
    ).one_or_none()
    return None if row is None else _passkey(row)


async def insert_passkey(
    session: AsyncSession,
    *,
    user_key: int,
    credential_id: bytes,
    public_key: bytes,
    sign_count: int,
    transports: list[str],
    aaguid: uuid.UUID | None,
    backup_eligible: bool,
    backed_up: bool,
    name: str,
    now: dt.datetime,
) -> PasskeyRecord:
    """Store a verified registration; a credential id already stored raises ``IntegrityError``."""
    result = await session.execute(
        insert(Passkey)
        .values(
            user_key=user_key,
            credential_id=credential_id,
            public_key=public_key,
            sign_count=sign_count,
            transports=transports,
            aaguid=aaguid,
            backup_eligible=backup_eligible,
            backed_up=backed_up,
            name=name,
            created_at=now,
        )
        .returning(*_PASSKEY_COLUMNS)
    )
    return _passkey(result.one())


async def use_passkey(
    session: AsyncSession,
    passkey_key: int,
    *,
    expected_count: int,
    new_count: int,
    backed_up: bool,
    now: dt.datetime,
) -> bool:
    """Record a sign-in: the new count, the backup state and the time. A compare-and-set on the count
    that was verified, so of two sign-ins that read the same count only one is recorded."""
    result = await session.execute(
        update(Passkey)
        .where(Passkey.passkey_key == passkey_key, Passkey.sign_count == expected_count)
        .values(sign_count=new_count, backed_up=backed_up, last_used_at=now)
    )
    return rows_affected(result) == 1


async def delete_sign_in_leftovers(session: AsyncSession, user_key: int) -> None:
    """Remove a tombstoned person's passkeys, sign-in flows and source folder grants."""
    await session.execute(delete(Passkey).where(Passkey.user_key == user_key))
    await session.execute(delete(AuthFlow).where(AuthFlow.user_key == user_key))
    await session.execute(delete(UserSourceRoot).where(UserSourceRoot.user_key == user_key))


async def rename_passkey(
    session: AsyncSession, user_key: int, passkey_id: uuid.UUID, name: str
) -> PasskeyRecord | None:
    result = await session.execute(
        update(Passkey)
        .where(Passkey.id == passkey_id, Passkey.user_key == user_key)
        .values(name=name)
        .returning(*_PASSKEY_COLUMNS)
    )
    row = result.one_or_none()
    return None if row is None else _passkey(row)


async def delete_passkey(
    session: AsyncSession, user_key: int, passkey_id: uuid.UUID
) -> PasskeyRecord | None:
    result = await session.execute(
        delete(Passkey)
        .where(Passkey.id == passkey_id, Passkey.user_key == user_key)
        .returning(*_PASSKEY_COLUMNS)
    )
    row = result.one_or_none()
    return None if row is None else _passkey(row)


async def sign_in_ways(
    session: AsyncSession, user_key: int, *, excluding: uuid.UUID
) -> SignInWays | None:
    """What a person would have left without the passkey ``excluding``. The person's row is locked for
    the transaction, so two removals at once cannot each leave the other one behind."""
    others = (
        select(func.count())
        .select_from(Passkey)
        .where(Passkey.user_key == user_key, Passkey.id != excluding)
        .scalar_subquery()
    )
    row = (
        await session.execute(
            select(User.password_hash.is_not(None), User.oidc_subject.is_not(None), others)
            .where(User.user_key == user_key)
            .with_for_update()
        )
    ).one_or_none()
    return None if row is None else SignInWays(bool(row[0]), bool(row[1]), int(row[2]))


async def insert_flow(
    session: AsyncSession,
    *,
    kind: str,
    challenge: bytes,
    user_key: int | None,
    session_key: int | None,
    now: dt.datetime,
    expires_at: dt.datetime,
) -> uuid.UUID:
    """Start a passkey ceremony: its challenge, whom it is for and when it ends."""
    result = await session.execute(
        insert(AuthFlow)
        .values(
            kind=kind,
            challenge=challenge,
            user_key=user_key,
            session_key=session_key,
            created_at=now,
            expires_at=expires_at,
        )
        .returning(AuthFlow.id)
    )
    return result.scalar_one()


async def consume_flow(
    session: AsyncSession, flow_id: uuid.UUID, kind: str, now: dt.datetime
) -> FlowRecord | None:
    """Spend a ceremony once (A9, ``uq_auth_flows_id``): one ``UPDATE ... RETURNING``, so of two
    concurrent verifications one wins. ``None`` when it is unknown, of another kind, used or expired."""
    result = await session.execute(
        update(AuthFlow)
        .where(
            AuthFlow.id == flow_id,
            AuthFlow.kind == kind,
            AuthFlow.used_at.is_(None),
            AuthFlow.expires_at > now,
        )
        .values(used_at=now)
        .returning(AuthFlow.challenge, AuthFlow.user_key, AuthFlow.session_key)
    )
    row = result.one_or_none()
    if row is None or row.challenge is None:
        return None
    return FlowRecord(bytes(row.challenge), row.user_key, row.session_key)


# --- pruning -------------------------------------------------------------------------------


async def delete_expired_sessions(session: AsyncSession, before: dt.datetime) -> int:
    """Delete up to ``PRUNE_BATCH`` sessions past their absolute expiry (A14, ``ix_user_sessions_expires``)."""
    doomed = (
        select(UserSession.session_key).where(UserSession.expires_at < before).limit(PRUNE_BATCH)
    )
    result = await session.execute(delete(UserSession).where(UserSession.session_key.in_(doomed)))
    return rows_affected(result)


async def delete_expired_flows(session: AsyncSession, before: dt.datetime) -> int:
    """Delete up to ``PRUNE_BATCH`` sign-in flows past their expiry (A14, ``ix_auth_flows_expires``)."""
    keys = select(AuthFlow.flow_key).where(AuthFlow.expires_at < before).limit(PRUNE_BATCH)
    result = await session.execute(delete(AuthFlow).where(AuthFlow.flow_key.in_(keys)))
    return rows_affected(result)


async def prune_audit(session: AsyncSession, before: dt.datetime) -> int:
    """Delete the audit rows older than ``before`` through ``op_audit_prune``, the one delete path;
    the function refuses a cut-off closer than 400 days."""
    result = await session.execute(text('SELECT op_audit_prune(:before)'), {'before': before})
    return int(result.scalar_one())
