"""An in-memory world for the sign-in tests: people, sessions, keys, setup links and the audit log.

The services call ``src.db.repos.accounts`` and ``audit_events`` through a ``credential_tx``; this module
replaces all three with dictionaries, so the whole path from a request to a cookie runs with no database.
The statements themselves are proven on PostgreSQL in ``tests/db`` (``-m db``). A rate limiter on the
memory storage of ``limits`` stands in for Valkey.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from argon2 import PasswordHasher
from argon2.profiles import CHEAPEST
from limits.aio.storage import MemoryStorage

from src.db.repos import accounts, audit_events
from src.domain.account_records import KeyRecord, SessionRecord, SetupLink, UserRecord
from src.services.accounts import audit, credentials, rate_limits, setup_links, sign_in
from src.services.server_settings import store
from src.services.server_settings.model import ServerSettings, UnreadableServerSettingsError


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import pytest

PASSWORD = 'a long phrase about happy cats'
HASHED = PasswordHasher.from_parameters(CHEAPEST).hash(PASSWORD)
NOW = dt.datetime.now(dt.UTC)


@dataclass
class World:
    """Everything the fake repositories hold."""

    users: dict[int, UserRecord] = field(default_factory=dict)
    passkeys: dict[int, int] = field(default_factory=dict)
    sessions: dict[int, dict[str, Any]] = field(default_factory=dict)
    keys: dict[bytes, KeyRecord] = field(default_factory=dict)
    flows: list[dict[str, Any]] = field(default_factory=list)
    audit: list[dict[str, Any]] = field(default_factory=list)
    touches: int = 0
    server_settings: dict[str, Any] = field(default_factory=dict)
    """The stored server settings document (sparse: a section nobody saved is absent)."""
    settings_revision: int = 1
    settings_unreadable: bool = False

    def sign_in_is(self, **fields: Any) -> None:
        """Save these fields of the ``sign_in`` section, as an administrator's change would (a new revision)."""
        self.server_settings = {
            **self.server_settings,
            'sign_in': {**self.server_settings.get('sign_in', {}), **fields},
        }
        self.settings_revision += 1

    def add_user(self, **changes: Any) -> UserRecord:
        key = len(self.users) + 1
        base = UserRecord(
            user_key=key,
            id=uuid.uuid4(),
            email=f'person{key}@example.test',
            display_name=f'Person {key}',
            role='user',
            is_owner=False,
            state='active',
            password_hash=HASHED,
            password_changed_at=None,
            pin_hash=None,
            require_passkey=False,
            created_at=NOW,
            last_sign_in_at=None,
        )
        user = replace(base, **changes)
        self.users[user.user_key] = user
        return user

    def session_of(self, row: dict[str, Any]) -> SessionRecord:
        user = self.users[row['user_key']]
        return SessionRecord(
            session_key=row['session_key'],
            id=row['id'],
            user_key=row['user_key'],
            auth_method=row['auth_method'],
            created_at=row['created_at'],
            last_seen_at=row['last_seen_at'],
            idle_expires_at=row['idle_expires_at'],
            expires_at=row['expires_at'],
            reauth_at=row['reauth_at'],
            elevated_at=row['elevated_at'],
            elevated_until=row['elevated_until'],
            revoked_at=row['revoked_at'],
            user_id=user.id,
            role=user.role,
            is_owner=user.is_owner,
            state=user.state,
        )

    def kinds(self) -> list[str]:
        return [row['kind'] for row in self.audit]


class _Session:
    """What ``credential_tx`` yields: nothing, the fakes ignore it."""


def install(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the services at ``world`` and the limiter at memory."""

    @asynccontextmanager
    async def tx(_reason: str) -> AsyncIterator[_Session]:
        yield _Session()

    for module in (credentials, audit, sign_in, setup_links):
        monkeypatch.setattr(module, 'credential_tx', tx)

    async def current_sign_in() -> store.SignInRead:
        if world.settings_unreadable:
            raise UnreadableServerSettingsError(
                'the stored server settings do not validate (sign_in)'
            )
        return store.SignInRead(
            ServerSettings.sign_in_from_document(world.server_settings), world.settings_revision
        )

    monkeypatch.setattr(store, 'current_sign_in', current_sign_in)

    def patch(name: str, function: Any) -> None:
        monkeypatch.setattr(accounts, name, function)

    async def user_by_email(_s: Any, email: str) -> UserRecord | None:
        return next(
            (u for u in world.users.values() if (u.email or '').lower() == email.lower()), None
        )

    async def user_by_key(_s: Any, key: int) -> UserRecord | None:
        return world.users.get(key)

    async def owner_state(_s: Any) -> str | None:
        return next((u.state for u in world.users.values() if u.is_owner), None)

    async def count_passkeys(_s: Any, key: int) -> int:
        return world.passkeys.get(key, 0)

    async def mark_signed_in(_s: Any, key: int, now: dt.datetime) -> None:
        world.users[key] = replace(world.users[key], last_sign_in_at=now)

    async def set_password(_s: Any, key: int, hashed: str, now: dt.datetime) -> None:
        world.users[key] = replace(world.users[key], password_hash=hashed, password_changed_at=now)

    async def store_rehash(_s: Any, key: int, hashed: str) -> None:
        world.users[key] = replace(world.users[key], password_hash=hashed)

    async def activate(_s: Any, key: int, _now: dt.datetime) -> bool:
        if world.users[key].state != 'pending':
            return False
        world.users[key] = replace(world.users[key], state='active')
        return True

    async def set_profile(_s: Any, key: int, name: str | None, email: str | None) -> None:
        if email is not None and any(
            u.email == email and u.user_key != key for u in world.users.values()
        ):
            from sqlalchemy.exc import IntegrityError

            raise IntegrityError('INSERT', {}, Exception('uq_users_email'))
        changes: dict[str, Any] = {
            k: v for k, v in (('display_name', name), ('email', email)) if v is not None
        }
        world.users[key] = replace(world.users[key], **changes)

    async def insert_session(_s: Any, **kw: Any) -> tuple[int, uuid.UUID]:
        key = len(world.sessions) + 1
        world.sessions[key] = {
            'session_key': key,
            'id': uuid.uuid4(),
            'user_key': kw['user_key'],
            'token_sha256': kw['token_sha256'],
            'auth_method': kw['auth_method'],
            'created_at': kw['now'],
            'last_seen_at': kw['now'],
            'idle_expires_at': kw['idle_expires_at'],
            'expires_at': kw['expires_at'],
            'reauth_at': kw.get('reauth_at') or kw['now'],
            'elevated_at': kw.get('elevated_at'),
            'elevated_until': kw.get('elevated_until'),
            'revoked_at': None,
            'ip': kw['ip'],
            'user_agent': kw['user_agent'],
        }
        return key, world.sessions[key]['id']

    async def session_by_token(_s: Any, digest: bytes) -> SessionRecord | None:
        row = next((r for r in world.sessions.values() if r['token_sha256'] == digest), None)
        return None if row is None else world.session_of(row)

    async def touch_session(
        _s: Any,
        key: int,
        *,
        now: dt.datetime,
        older_than: dt.datetime,
        idle_expires_at: dt.datetime,
    ) -> bool:
        row = world.sessions[key]
        if row['revoked_at'] is None and row['last_seen_at'] < older_than:
            row.update(last_seen_at=now, idle_expires_at=idle_expires_at)
            world.touches += 1
            return True
        return False

    async def revoke_session(_s: Any, key: int, reason: str, now: dt.datetime) -> bool:
        row = world.sessions[key]
        if row['revoked_at'] is not None:
            return False
        row.update(revoked_at=now, revoked_reason=reason)
        return True

    async def revoke_user_sessions(
        _s: Any,
        user_key: int,
        reason: str,
        now: dt.datetime,
        *,
        except_session_key: int | None = None,
    ) -> int:
        count = 0
        for row in world.sessions.values():
            if (
                row['user_key'] == user_key
                and row['revoked_at'] is None
                and row['session_key'] != except_session_key
            ):
                row.update(revoked_at=now, revoked_reason=reason)
                count += 1
        return count

    async def key_by_secret(_s: Any, digest: bytes) -> KeyRecord | None:
        return world.keys.get(digest)

    async def touch_key(
        _s: Any, key_key: int, *, now: dt.datetime, older_than: dt.datetime
    ) -> bool:
        world.touches += 1
        return True

    async def supersede_setup_flows(_s: Any, user_key: int, now: dt.datetime) -> int:
        count = 0
        for flow in world.flows:
            if flow['user_key'] == user_key and flow['used_at'] is None:
                flow['used_at'] = now
                count += 1
        return count

    async def insert_setup_flow(
        _s: Any, *, user_key: int, token_sha256: bytes, now: dt.datetime, expires_at: dt.datetime
    ) -> uuid.UUID:
        flow: dict[str, Any] = {
            'id': uuid.uuid4(),
            'user_key': user_key,
            'token': token_sha256,
            'expires_at': expires_at,
            'used_at': None,
        }
        world.flows.append(flow)
        return uuid.UUID(str(flow['id']))

    def live(flow: dict[str, Any], digest: bytes, now: dt.datetime) -> bool:
        return flow['token'] == digest and flow['used_at'] is None and flow['expires_at'] > now

    async def setup_link_by_token(_s: Any, digest: bytes, now: dt.datetime) -> SetupLink | None:
        flow = next((f for f in world.flows if live(f, digest, now)), None)
        return (
            None
            if flow is None
            else SetupLink(flow['id'], flow['expires_at'], world.users[flow['user_key']])
        )

    async def redeem_setup_flow(_s: Any, digest: bytes, now: dt.datetime) -> int | None:
        flow = next((f for f in world.flows if live(f, digest, now)), None)
        if flow is None:
            return None
        flow['used_at'] = now
        return flow['user_key']

    async def insert_event(_s: Any, **row: Any) -> uuid.UUID:
        world.audit.append(row)
        return uuid.uuid4()

    for name, function in list(locals().items()):
        if name in vars(accounts) and callable(function):
            patch(name, function)
    monkeypatch.setattr(audit_events, 'insert_event', insert_event)

    storage = new_memory_storage()
    monkeypatch.setattr(rate_limits, '_build_storage', lambda: storage)
    rate_limits._Process.limiter = None


class _NoLock:
    """An async lock that never blocks: one test thread, and no event loop owns it."""

    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


SWEEP = '_MemoryStorage__schedule_expiry'
"""The name-mangled method of limits' MemoryStorage that starts its expiry sweep."""


async def _no_sweep() -> None:
    return None


def new_memory_storage() -> Any:
    """``limits`` memory storage for the tests, with locks no event loop owns.

    ``TestClient`` without ``with`` runs each request in its own event loop; the stock storage's
    expiry task holds an ``asyncio.Lock`` across a thread call, so under load a request could end
    holding it and the next request failed with ``bound to a different event loop``.
    """
    storage: Any = MemoryStorage()
    storage.locks = defaultdict(_NoLock)
    # The expiry sweep reads a list off-thread, awaits, then writes back ``events[key][:cutoff]``; with no
    # locks a hit landing in that gap shifts the list and the write-back drops the oldest live entry, so an
    # exhausted budget came back one hit short now and then. The moving window checks timestamps itself.
    storage.__dict__[SWEEP] = _no_sweep
    return storage


def token_hash(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()
