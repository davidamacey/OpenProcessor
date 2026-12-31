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
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from _world import NOW, World, install
from sqlalchemy.exc import IntegrityError

from src.db.repos import account_deletion, account_usage, accounts, audit_events, project_counts
from src.domain.account_records import AuditRow, PersonRow, SessionRow, UserRecord
from src.services.accounts import account, admin, deletion


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import pytest

    from src.db.repos.account_usage import ProjectRef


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
    owned: dict[int, list[uuid.UUID]] = field(default_factory=dict)
    bytes_of: dict[uuid.UUID, int] = field(default_factory=dict)
    photos_of: dict[uuid.UUID, int] = field(default_factory=dict)
    roots: dict[int, list[str]] = field(default_factory=dict)
    delete_after: dict[int, dt.datetime | None] = field(default_factory=dict)
    refs: dict[int, list[ProjectRef]] = field(default_factory=dict)
    waiting: dict[int, list[str]] = field(default_factory=dict)
    """Names of the libraries a person still owns that are not being deleted."""
    leftovers_deleted: list[int] = field(default_factory=list)
    forgotten: list[int] = field(default_factory=list)
    """People whose share rows ``forget_user`` was asked to clear."""
    hidden: set[int] = field(default_factory=set)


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

    async def audit_count(
        _s: Any,
        *,
        cap: int,
        subject_user_key: int | None = None,
        kind: str | None = None,
        at_or_after: dt.datetime | None = None,
        before: dt.datetime | None = None,
    ) -> int:
        matched = await audit_page(
            _s,
            subject_user_key=subject_user_key,
            kind=kind,
            at_or_after=at_or_after,
            before=before,
            limit=len(world.audit),
        )
        return min(len(matched), cap)

    def person_row(user: UserRecord) -> PersonRow:
        return PersonRow(
            user_key=user.user_key,
            id=user.id,
            email=user.email,
            display_name=user.display_name,
            role=user.role,
            is_owner=user.is_owner,
            state=user.state,
            has_password=user.password_hash is not None,
            require_passkey=user.require_passkey,
            oidc_linked=user.user_key in extra.oidc,
            quota_bytes=extra.quotas.get(user.user_key),
            created_at=user.created_at,
            last_sign_in_at=user.last_sign_in_at,
            disabled_at=extra.disabled_at.get(user.user_key),
            delete_after=extra.delete_after.get(user.user_key),
        )

    async def people_page(
        _s: Any,
        *,
        state: str | None,
        q: str | None,
        after: tuple[dt.datetime, int] | None,
        limit: int,
    ) -> list[PersonRow]:
        people = [
            u
            for u in world.users.values()
            if (u.state == state if state is not None else u.state != 'deleted')
            and (
                not q or q.lower() in u.display_name.lower() or q.lower() in (u.email or '').lower()
            )
        ]
        people.sort(key=lambda u: (u.created_at, u.user_key), reverse=True)
        if after is not None:
            people = [u for u in people if (u.created_at, u.user_key) < after]
        return [person_row(u) for u in people[: limit + 1]]

    async def person_by_id(
        _s: Any, public_id: uuid.UUID, *, lock: bool = False
    ) -> PersonRow | None:
        found = next((u for u in world.users.values() if u.id == public_id), None)
        return None if found is None else person_row(found)

    async def user_key_of(_s: Any, public_id: uuid.UUID) -> int | None:
        found = next((u for u in world.users.values() if u.id == public_id), None)
        return None if found is None else found.user_key

    async def passkey_counts(_s: Any, keys: list[int]) -> dict[int, int]:
        return {k: world.passkeys[k] for k in keys if world.passkeys.get(k)}

    async def set_display_name(_s: Any, key: int, name: str, _now: dt.datetime) -> None:
        world.users[key] = replace(world.users[key], display_name=name)

    async def set_require_passkey(_s: Any, key: int, required: bool, _now: dt.datetime) -> None:
        world.users[key] = replace(world.users[key], require_passkey=required)

    async def owned_projects(_s: Any, keys: list[int]) -> dict[int, list[uuid.UUID]]:
        return {k: extra.owned[k] for k in keys if k in extra.owned}

    async def waiting_library_names(_s: Any, keys: list[int]) -> dict[int, list[str]]:
        return {k: extra.waiting[k] for k in keys if k in extra.waiting}

    async def uploaded_bytes(_s: Any, ids: list[uuid.UUID]) -> dict[uuid.UUID, int]:
        return {p: extra.bytes_of[p] for p in ids if p in extra.bytes_of}

    async def source_roots_of(_s: Any, keys: list[int]) -> dict[int, list[str]]:
        return {k: extra.roots[k] for k in keys if k in extra.roots}

    async def project_totals(_s: Any, ids: list[uuid.UUID]) -> dict[uuid.UUID, Any]:
        return {p: SimpleNamespace(images=extra.photos_of.get(p, 0)) for p in ids}

    async def schedule_deletion(
        _s: Any, key: int, _now: dt.datetime, delete_after: dt.datetime
    ) -> None:
        world.users[key] = replace(world.users[key], state='deleting')
        extra.delete_after[key] = delete_after

    async def cancel_deletion(_s: Any, key: int, state: str, _now: dt.datetime) -> None:
        world.users[key] = replace(world.users[key], state=state)
        extra.delete_after[key] = None

    async def people_due_for_deletion(
        _s: Any, now: dt.datetime, limit: int
    ) -> list[tuple[int, uuid.UUID]]:
        due = [
            (k, world.users[k].id)
            for k, when in extra.delete_after.items()
            if world.users[k].state == 'deleting' and when is not None and when <= now
        ]
        return due[:limit]

    async def tombstone_user(_s: Any, key: int, now: dt.datetime) -> bool:
        if world.users[key].state != 'deleting':
            return False
        world.users[key] = replace(
            world.users[key],
            state='deleted',
            email=None,
            display_name='',
            password_hash=None,
            pin_hash=None,
            require_passkey=False,
        )
        extra.oidc.pop(key, None)
        return True

    async def delete_sign_in_leftovers(_s: Any, key: int) -> None:
        extra.leftovers_deleted.append(key)
        world.passkeys.pop(key, None)

    async def owned_project_refs(_s: Any, key: int) -> list[ProjectRef]:
        return list(extra.refs.get(key, []))

    async def forget_user(_s: Any, key: int) -> int:
        extra.forgotten.append(key)
        return 0

    @asynccontextmanager
    async def tx(_reason: str) -> AsyncIterator[FakeSession]:
        yield FakeSession()

    monkeypatch.setattr(account, 'credential_tx', tx)
    monkeypatch.setattr(deletion, 'credential_tx', tx)
    monkeypatch.setattr(deletion, 'forget_user', forget_user)
    monkeypatch.setattr(account_usage, 'owned_project_refs', owned_project_refs)
    monkeypatch.setattr(admin, 'credential_tx', tx)
    monkeypatch.setattr(account_usage, 'owned_projects', owned_projects)
    monkeypatch.setattr(account_usage, 'waiting_library_names', waiting_library_names)
    monkeypatch.setattr(account_usage, 'uploaded_bytes', uploaded_bytes)
    monkeypatch.setattr(account_usage, 'source_roots_of', source_roots_of)
    monkeypatch.setattr(project_counts, 'project_totals', project_totals)
    monkeypatch.setattr(audit_events, 'page', audit_page)
    monkeypatch.setattr(audit_events, 'count_capped', audit_count)
    monkeypatch.setattr(account_deletion, 'schedule_deletion', schedule_deletion)
    monkeypatch.setattr(account_deletion, 'cancel_deletion', cancel_deletion)
    monkeypatch.setattr(account_deletion, 'people_due_for_deletion', people_due_for_deletion)
    monkeypatch.setattr(account_deletion, 'tombstone_user', tombstone_user)
    for name, function in (
        ('delete_sign_in_leftovers', delete_sign_in_leftovers),
        ('people_page', people_page),
        ('person_by_id', person_by_id),
        ('user_key_of', user_key_of),
        ('passkey_counts', passkey_counts),
        ('set_display_name', set_display_name),
        ('set_require_passkey', set_require_passkey),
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
