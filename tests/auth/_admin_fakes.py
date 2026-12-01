"""In-memory stand-ins for the admin statements of ``src.db.repos.accounts``, on top of ``_world``.

``_world.install`` fakes sign-in's statements; this adds the statements the admin and account
services call, over the same :class:`World`. The statements themselves are proven on PostgreSQL in
``tests/db/test_accounts_plans.py`` (``-m db``).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from _world import NOW, World, install
from sqlalchemy.exc import IntegrityError

from src.db.repos import accounts
from src.domain.account_records import UserRecord


if TYPE_CHECKING:
    import datetime as dt

    import pytest


@dataclass
class AdminWorld:
    """The extra columns the fakes track beside the base :class:`World`."""

    base: World
    quotas: dict[int, int | None] = field(default_factory=dict)
    disabled_at: dict[int, dt.datetime | None] = field(default_factory=dict)
    oidc: dict[int, tuple[str, str]] = field(default_factory=dict)
    created_by: dict[int, int | None] = field(default_factory=dict)
    keys_revoked: list[int] = field(default_factory=list)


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

    for name, function in (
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
