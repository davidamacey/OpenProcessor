"""In-memory stand-ins for ``src.db.repos.api_keys``: a person's keys, a library table and the audit log.

Each function filters on ``user_key`` as the real statement does, and a key made here is also stored in the
``World`` of ``_world.py`` so it authenticates like any other. The statements themselves, the order and the
filters, are proved on PostgreSQL in ``tests/db`` (``-m db``).
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from src.db.repos import api_keys as repo
from src.db.session import current_actor
from src.domain.account_records import KeyRecord
from src.domain.api_key_records import KeyRow, OwnedLibrary
from src.services.accounts import credentials


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import AsyncIterator, Sequence

    import pytest
    from _world import World

    from src.db.session import Actor


@dataclass
class KeyStore:
    world: World
    rows: dict[int, dict[str, Any]] = field(default_factory=dict)
    libraries: dict[uuid.UUID, tuple[int, str]] = field(default_factory=dict)
    actors: list[Actor | None] = field(default_factory=list)
    """The actor bound each time a transaction opened (what the account policies would see)."""

    def add_library(self, owner: int, name: str = 'Holiday') -> uuid.UUID:
        library = uuid.uuid4()
        self.libraries[library] = (owner, name)
        return library

    def digest_of(self, key_key: int) -> bytes:
        return self.rows[key_key]['digest']


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


def install(store: KeyStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake the statements and the database session; the real ``credentials`` transaction helpers run, so
    ``store.actors`` records the actor each one binds."""

    @asynccontextmanager
    async def deployment(session: _Session, _reason: str) -> AsyncIterator[_Session]:
        store.actors.append(current_actor())
        yield session

    monkeypatch.setattr(credentials, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(credentials, 'deployment_tx', deployment)

    def row_of(r: dict[str, Any]) -> KeyRow:
        library = store.libraries.get(r['project_id'])
        return KeyRow(
            key_key=r['key_key'],
            id=r['id'],
            name=r['name'],
            prefix=r['prefix'],
            scopes=r['scopes'],
            project_id=r['project_id'],
            project_name=None if library is None else library[1],
            created_at=r['created_at'],
            last_used_at=None,
            expires_at=r['expires_at'],
            revoked_at=r['revoked_at'],
        )

    async def list_person_keys(
        _s: Any, user_key: int, *, after: Sequence[Any] | None, limit: int
    ) -> tuple[list[KeyRow], list[Any]]:
        mine = [
            r
            for r in store.rows.values()
            if r['user_key'] == user_key and r['kind'] == 'person' and r['revoked_at'] is None
        ]
        mine.sort(key=lambda r: (r['created_at'], r['key_key']), reverse=True)
        if after is not None:
            mine = [r for r in mine if (r['created_at'], r['key_key']) < (after[0], after[1])]
        page = mine[: limit + 1]
        mappings = [{'k0': r['created_at'], 'k1': r['key_key']} for r in page]
        return [row_of(r) for r in page], mappings

    async def count_person_keys(_s: Any, user_key: int) -> int:
        return sum(
            1
            for r in store.rows.values()
            if r['user_key'] == user_key and r['kind'] == 'person' and r['revoked_at'] is None
        )

    async def owned_libraries(_s: Any, user_key: int) -> list[OwnedLibrary]:
        return [OwnedLibrary(i, n) for i, (o, n) in store.libraries.items() if o == user_key]

    async def owned_library(_s: Any, user_key: int, project_id: uuid.UUID) -> OwnedLibrary | None:
        found = store.libraries.get(project_id)
        return None if found is None or found[0] != user_key else OwnedLibrary(project_id, found[1])

    async def insert_key(_s: Any, **values: Any) -> tuple[int, uuid.UUID]:
        key_key = len(store.rows) + 1
        key_id = uuid.uuid4()
        store.rows[key_key] = {
            **values,
            'key_key': key_key,
            'id': key_id,
            'digest': values['secret_sha256'],
            'revoked_at': None,
            'scopes': list(values['scopes']),
        }
        user = store.world.users[values['user_key']]
        store.world.keys[values['secret_sha256']] = KeyRecord(
            key_key=key_key,
            id=key_id,
            kind='person',
            service_name=None,
            project_id=values['project_id'],
            scopes=list(values['scopes']),
            last_used_at=None,
            expires_at=values['expires_at'],
            revoked_at=None,
            user_key=user.user_key,
            user_id=user.id,
            role=user.role,
            is_owner=user.is_owner,
            state=user.state,
        )
        return key_key, key_id

    async def revoke_person_key(
        _s: Any, user_key: int, key_id: uuid.UUID, now: dt.datetime
    ) -> uuid.UUID | None:
        for r in store.rows.values():
            if (
                r['id'] == key_id
                and r['user_key'] == user_key
                and r['kind'] == 'person'
                and r['revoked_at'] is None
            ):
                r['revoked_at'] = now
                digest = r['digest']
                store.world.keys[digest] = replace(store.world.keys[digest], revoked_at=now)
                return r['project_id'] or uuid.UUID(int=0)
        return None

    for function in (
        list_person_keys,
        count_person_keys,
        owned_libraries,
        owned_library,
        insert_key,
        revoke_person_key,
    ):
        monkeypatch.setattr(repo, function.__name__, function)
