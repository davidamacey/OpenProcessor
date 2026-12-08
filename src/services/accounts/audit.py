"""The audit writer: one row for every security act (chapter 13 section 5).

``record_in`` writes in the caller's transaction, so an act and its row commit together;
``record`` opens its own transaction for acts that end without one (a refused sign-in, a rate
limit). A kind or outcome outside the closed lists of ``src.domain.access`` is a bug and raises.
``detail`` holds codes, counts and public ids: a key that names a secret, a token, a password, a
PIN, an email or a name is refused before it reaches the database, and the whole object is at most
2,048 bytes (the table's check).
"""

from __future__ import annotations

import ipaddress
import json
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import audit_events
from src.domain.access import AUDIT_KINDS, AUDIT_OUTCOMES
from src.services.accounts.credentials import credential_tx


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


MAX_USER_AGENT_BYTES: Final = 512
MAX_DETAIL_BYTES: Final = 2048
_FORBIDDEN_KEYS: Final = frozenset(
    {
        'token',
        'secret',
        'password',
        'pin',
        'email',
        'name',
        'display_name',
        'cookie',
        'authorization',
        'key',
        'credential',
    }
)
_FORBIDDEN_SUFFIXES: Final = ('_token', '_secret', '_password', '_pin', '_email', '_name', '_hash')


class AuditDetailError(ValueError):
    """The ``detail`` of an audit event holds something it must not."""


@dataclass(frozen=True, slots=True)
class AuditContext:
    """Who and where an event came from: the request's address and browser, and the credential."""

    ip: str | None = None
    user_agent: str = ''
    actor_user_key: int | None = None
    session_id: uuid.UUID | None = None
    api_key_id: uuid.UUID | None = None


def _clean_ip(ip: str | None) -> str | None:
    if ip is None:
        return None
    try:
        return str(ipaddress.ip_address(ip))
    except ValueError:
        return None


def _clean_user_agent(user_agent: str) -> str:
    return user_agent.encode()[:MAX_USER_AGENT_BYTES].decode(errors='ignore')


def _check_value(key: str, value: Any) -> None:
    if value is None or isinstance(value, (bool, int, float)):
        return
    if isinstance(value, str):
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_value(key, item)
        return
    msg = f'audit detail {key!r} must be a string, a number, a boolean or a list of them'
    raise AuditDetailError(msg)


def clean_detail(detail: dict[str, Any] | None) -> dict[str, Any]:
    """The detail as it is stored, or :class:`AuditDetailError` when a key or a size is not allowed."""
    detail = detail or {}
    for key, value in detail.items():
        lowered = key.lower()
        if lowered in _FORBIDDEN_KEYS or lowered.endswith(_FORBIDDEN_SUFFIXES):
            msg = f'audit detail may not carry {key!r}: codes, counts and public ids only'
            raise AuditDetailError(msg)
        _check_value(key, value)
    if len(json.dumps(detail, separators=(',', ':')).encode()) > MAX_DETAIL_BYTES:
        msg = f'audit detail is over {MAX_DETAIL_BYTES} bytes'
        raise AuditDetailError(msg)
    return detail


async def record_in(
    session: AsyncSession,
    kind: str,
    outcome: str,
    context: AuditContext,
    *,
    subject_user_key: int | None = None,
    project_id: uuid.UUID | None = None,
    detail: dict[str, Any] | None = None,
) -> uuid.UUID:
    """Append one event in the caller's open transaction; answers the event's public id."""
    if kind not in AUDIT_KINDS:
        msg = f'not an audit kind: {kind!r}'
        raise ValueError(msg)
    if outcome not in AUDIT_OUTCOMES:
        msg = f'not an audit outcome: {outcome!r}'
        raise ValueError(msg)
    return await audit_events.insert_event(
        session,
        kind=kind,
        outcome=outcome,
        actor_user_key=context.actor_user_key,
        subject_user_key=subject_user_key,
        session_id=context.session_id,
        api_key_id=context.api_key_id,
        project_id=project_id,
        ip=_clean_ip(context.ip),
        user_agent=_clean_user_agent(context.user_agent),
        detail=clean_detail(detail),
    )


async def record(
    kind: str,
    outcome: str,
    context: AuditContext,
    *,
    subject_user_key: int | None = None,
    project_id: uuid.UUID | None = None,
    detail: dict[str, Any] | None = None,
) -> uuid.UUID:
    """Append one event in a transaction of its own (a refusal has no act to commit with)."""
    async with credential_tx(f'audit {kind}') as session:
        return await record_in(
            session,
            kind,
            outcome,
            context,
            subject_user_key=subject_user_key,
            project_id=project_id,
            detail=detail,
        )
