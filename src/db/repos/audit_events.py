"""The audit log's writer statement (``audit_events``, append only; chapter 13 section 5).

One insert, in the caller's transaction: an act and its audit row commit or fail together. Reads
(the admin log, a person's own activity) are the one statement ``page``. The table has a
trigger that refuses ``UPDATE`` and a ``DELETE`` outside ``op_audit_prune``.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import ColumnElement, func, insert, literal, select, tuple_
from sqlalchemy.orm import aliased

from src.db.models.accounts import AuditEvent, User
from src.domain.account_records import AuditRow


if TYPE_CHECKING:
    import datetime as dt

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


async def page(
    session: AsyncSession,
    *,
    subject_user_key: int | None = None,
    kind: str | None = None,
    at_or_after: dt.datetime | None = None,
    before: dt.datetime | None = None,
    after: tuple[dt.datetime, int] | None = None,
    limit: int,
) -> list[AuditRow]:
    """The audit log, newest first, keyset by (``at``, ``event_key``) (A12): the index of the filter that is
    given serves it (``ix_audit_events_subject``, ``_kind`` or ``_at``). The names are the people's current
    display names, read now and never stored. One row past ``limit`` is read so the caller knows whether a
    next page exists."""
    actor = aliased(User)
    subject = aliased(User)
    stmt = (
        select(
            AuditEvent.event_key,
            AuditEvent.id,
            AuditEvent.at,
            AuditEvent.kind,
            AuditEvent.outcome,
            actor.id.label('actor_user_id'),
            actor.display_name.label('actor_name'),
            subject.id.label('subject_user_id'),
            subject.display_name.label('subject_name'),
            AuditEvent.project_id,
            func.host(AuditEvent.ip).label('ip'),
            AuditEvent.user_agent,
            AuditEvent.detail,
        )
        .outerjoin(actor, actor.user_key == AuditEvent.actor_user_key)
        .outerjoin(subject, subject.user_key == AuditEvent.subject_user_key)
        .order_by(AuditEvent.at.desc(), AuditEvent.event_key.desc())
        .limit(limit + 1)
    )
    stmt = stmt.where(
        *_conditions(
            subject_user_key=subject_user_key, kind=kind, at_or_after=at_or_after, before=before
        )
    )
    if after is not None:
        stmt = stmt.where(tuple_(AuditEvent.at, AuditEvent.event_key) < tuple_(*after))
    return [AuditRow(**row._mapping) for row in (await session.execute(stmt)).all()]


def _conditions(
    *,
    subject_user_key: int | None,
    kind: str | None,
    at_or_after: dt.datetime | None,
    before: dt.datetime | None,
) -> list[ColumnElement[bool]]:
    """The log's filters as conditions; the same four narrow the page and its count."""
    found: list[ColumnElement[bool]] = []
    if subject_user_key is not None:
        found.append(AuditEvent.subject_user_key == subject_user_key)
    if kind is not None:
        found.append(AuditEvent.kind == kind)
    if at_or_after is not None:
        found.append(AuditEvent.at >= at_or_after)
    if before is not None:
        found.append(AuditEvent.at < before)
    return found


async def count_capped(
    session: AsyncSession,
    *,
    subject_user_key: int | None = None,
    kind: str | None = None,
    at_or_after: dt.datetime | None = None,
    before: dt.datetime | None = None,
    cap: int,
) -> int:
    """How many rows the filters match, never reading more than ``cap`` (the same indexes as :func:`page`)."""
    inner = (
        select(literal(1))
        .select_from(AuditEvent)
        .where(
            *_conditions(
                subject_user_key=subject_user_key, kind=kind, at_or_after=at_or_after, before=before
            )
        )
        .limit(cap)
    )
    counted = (
        await session.execute(select(func.count()).select_from(inner.subquery()))
    ).scalar_one()
    return int(counted)
