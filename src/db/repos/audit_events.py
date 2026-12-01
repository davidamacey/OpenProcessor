"""The audit log's writer statement (``audit_events``, append only; chapter 13 section 5).

One insert, in the caller's transaction: an act and its audit row commit or fail together. Reads
(the admin log, a person's own activity, A12) belong to the lane that serves them. The table has a
trigger that refuses ``UPDATE`` and a ``DELETE`` outside ``op_audit_prune``.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import insert

from src.db.models.accounts import AuditEvent


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


async def insert_event(
    session: AsyncSession,
    *,
    kind: str,
    outcome: str,
    actor_user_key: int | None,
    subject_user_key: int | None,
    session_id: uuid.UUID | None,
    api_key_id: uuid.UUID | None,
    project_id: uuid.UUID | None,
    ip: str | None,
    user_agent: str,
    detail: dict[str, Any],
) -> uuid.UUID:
    """Append one event and answer its public id."""
    result = await session.execute(
        insert(AuditEvent)
        .values(
            kind=kind,
            outcome=outcome,
            actor_user_key=actor_user_key,
            subject_user_key=subject_user_key,
            session_id=session_id,
            api_key_id=api_key_id,
            project_id=project_id,
            ip=ip,
            user_agent=user_agent,
            detail=detail,
        )
        .returning(AuditEvent.id)
    )
    return result.scalar_one()
