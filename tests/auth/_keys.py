"""A key in the in-memory world of ``_world.py``: the header a test sends and the record behind it."""

from __future__ import annotations

import uuid
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from src.domain.account_records import KeyRecord
from src.services.accounts.credentials import key_digest


if TYPE_CHECKING:
    from _world import World


def add_key(
    world: World, user_key: int | None, scopes: list[str], **changes: Any
) -> tuple[str, KeyRecord]:
    """Store a key of a person (or, with ``user_key=None``, of the service ``detection-worker``) and
    answer ``(the key as sent, its record)``."""
    user = None if user_key is None else world.users[user_key]
    base = KeyRecord(
        key_key=len(world.keys) + 1,
        id=uuid.uuid4(),
        kind='person' if user else 'service',
        service_name=None if user else 'detection-worker',
        project_id=None,
        scopes=scopes,
        last_used_at=None,
        expires_at=None,
        revoked_at=None,
        user_key=user_key,
        user_id=user.id if user else None,
        role=user.role if user else None,
        is_owner=user.is_owner if user else None,
        state=user.state if user else None,
    )
    secret = f'{len(world.keys) + 4096:064x}'
    record = replace(base, **changes)
    world.keys[key_digest(secret)] = record
    return f'op_abcd1234_{secret}', record


def bearer(key: str) -> dict[str, str]:
    return {'authorization': f'Bearer {key}'}
