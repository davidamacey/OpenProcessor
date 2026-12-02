"""In-memory stand-ins for the single sign-on statements of ``src.db.repos.oidc_flows`` and the two lookups
of ``src.db.repos.accounts`` that follow a provider account, over the worlds of ``_world`` and
``_admin_fakes``. The statements themselves are proven on PostgreSQL in ``tests/db`` (``-m db``)."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from _admin_fakes import AdminWorld, install_admin

from src.db.repos import accounts, oidc_flows
from src.services.accounts import oidc


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import AsyncIterator

    import pytest
    from _world import World

    from src.domain.account_records import SessionRecord, UserRecord


@dataclass
class OidcWorld:
    """The worlds the fakes read and write, and the flow rows."""

    extra: AdminWorld
    flows: list[dict[str, Any]] = field(default_factory=list)
    session_issuers: dict[int, str] = field(default_factory=dict)

    @property
    def world(self) -> World:
        return self.extra.base


def install_oidc(world: World, monkeypatch: pytest.MonkeyPatch) -> OidcWorld:
    extra = install_admin(world, monkeypatch)
    state = OidcWorld(extra)

    @asynccontextmanager
    async def tx(_reason: str) -> AsyncIterator[None]:
        yield None

    monkeypatch.setattr(oidc, 'credential_tx', tx)

    async def user_by_oidc(_s: Any, issuer: str, subject: str) -> UserRecord | None:
        key = next((k for k, link in extra.oidc.items() if link == (issuer, subject)), None)
        return None if key is None else world.users[key]

    async def session_by_key(_s: Any, key: int) -> SessionRecord | None:
        row = world.sessions.get(key)
        return None if row is None else world.session_of(row)

    async def insert_flow(_s: Any, **kw: Any) -> uuid.UUID:
        flow = {**kw, 'id': uuid.uuid4(), 'used_at': None, 'created_at': kw.pop('now')}
        state.flows.append(flow)
        return flow['id']

    async def claim_flow(
        _s: Any, *, token_sha256: bytes, browser_sha256: bytes, now: dt.datetime
    ) -> oidc_flows.OidcFlow | None:
        flow = next(
            (
                f
                for f in state.flows
                if f['token_sha256'] == token_sha256
                and f['browser_sha256'] == browser_sha256
                and f['kind'] in oidc_flows.OIDC_KINDS
                and f['used_at'] is None
                and f['expires_at'] > now
            ),
            None,
        )
        if flow is None:
            return None
        flow['used_at'] = now
        return oidc_flows.OidcFlow(
            id=flow['id'],
            kind=flow['kind'],
            nonce=flow['nonce'],
            code_verifier=flow['code_verifier'],
            return_to=flow['return_to'],
            user_key=flow['user_key'],
            session_key=flow['session_key'],
            created_at=flow['created_at'],
        )

    async def linked_subject(_s: Any, key: int) -> tuple[str, str] | None:
        return extra.oidc.get(key)

    async def quota_of(_s: Any, key: int) -> int | None:
        return extra.quotas.get(key)

    async def link_pending(_s: Any, key: int, issuer: str, subject: str, _now: dt.datetime) -> bool:
        user = world.users[key]
        if (
            user.state != 'pending'
            or user.is_owner
            or user.role != 'user'
            or user.password_hash is not None
            or key in extra.oidc
            or world.passkeys.get(key, 0)
        ):
            return False
        extra.oidc[key] = (issuer, subject)
        world.users[key] = replace(user, state='active')
        return True

    async def set_session_issuer(_s: Any, session_key: int, issuer: str) -> None:
        state.session_issuers[session_key] = issuer

    monkeypatch.setattr(accounts, 'user_by_oidc', user_by_oidc, raising=False)
    monkeypatch.setattr(accounts, 'session_by_key', session_by_key, raising=False)
    for name, function in (
        ('insert_flow', insert_flow),
        ('claim_flow', claim_flow),
        ('linked_subject', linked_subject),
        ('quota_of', quota_of),
        ('link_pending', link_pending),
        ('set_session_issuer', set_session_issuer),
    ):
        monkeypatch.setattr(oidc_flows, name, function)
    return state
