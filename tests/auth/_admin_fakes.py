"""In-memory stand-ins for the admin statements of ``src.db.repos.accounts``, on top of ``_world``.

``_world.install`` fakes sign-in's statements; this adds the statements the admin and account
services call, over the same :class:`World`. The statements themselves are proven on PostgreSQL in
``tests/db/test_accounts_plans.py`` (``-m db``).
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from _world import NOW, World, install
from sqlalchemy.exc import IntegrityError

from src.db.repos import accounts, audit_events
from src.domain.account_records import AuditRow, SessionRow, UserRecord
from src.services.accounts import account


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import pytest


class FakeSession:
    """What ``credential_tx`` yields: the fakes ignore it, but a savepoint must open and close."""

    @asynccontextmanager
    async def begin_nested(self) -> AsyncIterator[None]:
        yield


@dataclass
class AdminWorld:
    """The extra columns the fakes track beside the base :class:`World`."""

    base: World
    quotas: dict[int, int | None] = field(default_factory=dict)
    disabled_at: dict[int, dt.datetime | None] = field(default_factory=dict)
    oidc: dict[int, tuple[str, str]] = field(default_factory=dict)
    created_by: dict[int, int | None] = field(default_factory=dict)
    keys_revoked: list[int] = field(default_factory=list)
    elevation_ended: list[int] = field(default_factory=list)


def install_admin(world: World, monkeypatch: pytest.MonkeyPatch) -> AdminWorld:
    install(world, monkeypatch)
    extra = AdminWorld(world)

    async def insert_user(_s: Any, **kw: Any) -> UserRecord:
        email = kw['email']
        if any((u.email or '').lower() == email.lower() for u in world.users.values()):
            raise IntegrityError('INSERT', {}, Exception('uq_users_email'))
        key = len(world.users) + 1
        user = UserRecord(
            user_key=key,
            id=uuid.uuid4(),
            email=email,
            display_name=kw['display_name'],
            role=kw['role'],
            is_owner=False,
            state=kw['state'],
            password_hash=None,
            password_changed_at=None,
            pin_hash=None,
            require_passkey=kw['require_passkey'],
            created_at=kw['now'],
            last_sign_in_at=None,
        )
        world.users[key] = user
        extra.quotas[key] = kw['quota_bytes']
        extra.created_by[key] = kw['created_by_user_key']
        if kw['oidc_issuer'] is not None:
            extra.oidc[key] = (kw['oidc_issuer'], kw['oidc_subject'])
        return user

    async def set_role(_s: Any, key: int, role: str, _now: dt.datetime) -> None:
        world.users[key] = replace(world.users[key], role=role)

    async def set_quota(_s: Any, key: int, quota: int | None, _now: dt.datetime) -> None:
        extra.quotas[key] = quota

    async def set_user_state(
        _s: Any, key: int, state: str, _now: dt.datetime, disabled_at: dt.datetime | None
    ) -> None:
        world.users[key] = replace(world.users[key], state=state)
        extra.disabled_at[key] = disabled_at

    async def has_sign_in_method(_s: Any, key: int) -> bool:
        return (
            world.users[key].password_hash is not None
            or world.passkeys.get(key, 0) > 0
            or key in extra.oidc
        )

    async def revoke_user_keys(_s: Any, key: int, _now: dt.datetime) -> int:
        extra.keys_revoked.append(key)
        return 2

    async def sessions_page(
        _s: Any,
        user_key: int,
        *,
        now: dt.datetime,
        after: tuple[dt.datetime, int] | None,
        limit: int,
    ) -> list[SessionRow]:
        rows = [
            r
            for r in world.sessions.values()
            if r['user_key'] == user_key
            and r['revoked_at'] is None
            and r['expires_at'] > now
            and r['idle_expires_at'] > now
        ]
        rows.sort(key=lambda r: (r['last_seen_at'], r['session_key']), reverse=True)
        if after is not None:
            rows = [r for r in rows if (r['last_seen_at'], r['session_key']) < after]
        return [
            SessionRow(
                session_key=r['session_key'],
                id=r['id'],
                auth_method=r['auth_method'],
                created_at=r['created_at'],
                last_seen_at=r['last_seen_at'],
                expires_at=r['expires_at'],
                ip=r['ip'],
                user_agent=r['user_agent'],
            )
            for r in rows[: limit + 1]
        ]

    async def live_session_key(_s: Any, user_key: int, public_id: uuid.UUID) -> int | None:
        row = next((r for r in world.sessions.values() if r['id'] == public_id), None)
        if row is None or row['user_key'] != user_key or row['revoked_at'] is not None:
            return None
        return int(row['session_key'])

    async def end_elevation(_s: Any, session_key: int) -> None:
        extra.elevation_ended.append(session_key)

    async def oidc_linked(_s: Any, key: int) -> bool:
        return key in extra.oidc

    async def audit_page(
        _s: Any,
        *,
        subject_user_key: int | None = None,
        kind: str | None = None,
        at_or_after: dt.datetime | None = None,
        before: dt.datetime | None = None,
        after: tuple[dt.datetime, int] | None = None,
        limit: int,
    ) -> list[AuditRow]:
        rows = []
        for index, raw in enumerate(world.audit, start=1):
            at = NOW + dt.timedelta(seconds=index)
            actor = world.users.get(raw['actor_user_key'] or 0)
            subject = world.users.get(raw['subject_user_key'] or 0)
            rows.append(
                AuditRow(
                    event_key=index,
                    id=uuid.uuid4(),
                    at=at,
                    kind=raw['kind'],
                    outcome=raw['outcome'],
                    actor_user_id=None if actor is None else actor.id,
                    actor_name=None if actor is None else actor.display_name,
                    subject_user_id=None if subject is None else subject.id,
                    subject_name=None if subject is None else subject.display_name,
                    project_id=raw['project_id'],
                    ip=raw['ip'],
                    user_agent=raw['user_agent'],
                    detail=raw['detail'],
                )
            )
        rows = [
            r
            for r in rows
            if (subject_user_key is None or raw_subject(world, r) == subject_user_key)
            and (kind is None or r.kind == kind)
            and (at_or_after is None or r.at >= at_or_after)
            and (before is None or r.at < before)
            and (after is None or (r.at, r.event_key) < after)
        ]
        rows.sort(key=lambda r: (r.at, r.event_key), reverse=True)
        return rows[: limit + 1]

    @asynccontextmanager
    async def tx(_reason: str) -> AsyncIterator[FakeSession]:
        yield FakeSession()

    monkeypatch.setattr(account, 'credential_tx', tx)
    monkeypatch.setattr(audit_events, 'page', audit_page)
    for name, function in (
        ('sessions_page', sessions_page),
        ('live_session_key', live_session_key),
        ('end_elevation', end_elevation),
        ('oidc_linked', oidc_linked),
        ('insert_user', insert_user),
        ('set_role', set_role),
        ('set_quota', set_quota),
        ('set_user_state', set_user_state),
        ('has_sign_in_method', has_sign_in_method),
        ('revoke_user_keys', revoke_user_keys),
    ):
        monkeypatch.setattr(accounts, name, function, raising=False)
    return extra


__all__ = ['NOW', 'AdminWorld', 'install_admin']


def raw_subject(world: World, row: AuditRow) -> int | None:
    """The subject key of an audit row of the fake log (rows keep ids, the fake log keeps keys)."""
    return next((u.user_key for u in world.users.values() if u.id == row.subject_user_id), None)
