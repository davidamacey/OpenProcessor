"""Reads of the library's events and trips for the lists and the detail answer.

Every function takes a session already inside ``project_tx``. ``where`` is the conjuncts of the
library filter over ``photo_state s`` and ``params`` its bound values (``query.build``), so what
counts as a member a person can see is the filter's own rule (visibility, the exclusion rules of
chapter 5's view clauses). The list is keyset-paged on ``ix_event_details_range``
``(project_id, start_local DESC, entity_key DESC)``; the members of an event are read on the primary
key of ``membership_state``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, DateTime, bindparam, text

from src.db.queries.cover_ready import COVER_READY


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

CAP = 10_000
_KEYS = ARRAY(BigInteger())
# a member of the entity ``d.entity_key`` that the filter keeps
_VISIBLE_MEMBER = (
    'EXISTS (SELECT 1 FROM membership_state m JOIN photo_state s ON s.photo_key = m.subject_key '
    "WHERE m.entity_key = d.entity_key AND m.subject_kind = 'photo' AND {where})"
)


@dataclass(frozen=True)
class EventRow:
    entity_key: int
    entity_id: uuid.UUID
    kind: str
    start_local: dt.datetime
    end_local: dt.datetime
    place_label: str | None


@dataclass(frozen=True)
class MemberSummary:
    """The photos of an event a person can see: how many, and the first by time that has a picture to
    show as its cover (none when it holds only videos not yet analysed)."""

    entity_key: int
    n: int
    cover_photo_key: int | None


def _list_where(
    where: Sequence[str],
    *,
    kind: str | None,
    after: tuple[dt.datetime, int] | None,
    only: Sequence[int] | None,
) -> str:
    parts = ['d.project_id = CAST(:ev_project AS uuid)']
    if kind is not None:
        parts.append('e.kind = :ev_kind')
    if only is not None:
        parts.append('d.entity_key = ANY(:ev_only)')
    if after is not None:
        parts.append('(d.start_local, d.entity_key) < (:ev_after_local, :ev_after_key)')
    parts.append(_VISIBLE_MEMBER.format(where=' AND '.join(where)))
    return ' AND '.join(parts)


def _list_params(
    project: uuid.UUID,
    params: Mapping[str, Any],
    kind: str | None,
    after: tuple[dt.datetime, int] | None,
    only: Sequence[int] | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {**params, 'ev_project': str(project)}
    if only is not None:
        out['ev_only'] = sorted(set(only))
    if kind is not None:
        out['ev_kind'] = kind
    if after is not None:
        out['ev_after_local'], out['ev_after_key'] = after
    return out


async def event_page(
    session: AsyncSession,
    project: uuid.UUID,
    where: Sequence[str],
    params: Mapping[str, Any],
    *,
    kind: str | None,
    after: tuple[dt.datetime, int] | None,
    limit: int,
    only: Sequence[int] | None = None,
) -> list[EventRow]:
    """Up to ``limit`` events or trips with a visible member, newest start first, past ``after``; with
    ``only`` just those entity keys (the notable ones)."""
    sql = (
        'SELECT d.entity_key, e.entity_id, e.kind, d.start_local, d.end_local, d.place_label '  # nosec B608  constant fragments; values are bound
        'FROM event_details d JOIN entities e ON e.entity_key = d.entity_key '
        f'WHERE {_list_where(where, kind=kind, after=after, only=only)} '
        'ORDER BY d.start_local DESC, d.entity_key DESC LIMIT :ev_limit'
    )
    statement = text(sql)
    if after is not None:
        statement = statement.bindparams(bindparam('ev_after_local', type_=DateTime()))
    if only is not None:
        statement = statement.bindparams(bindparam('ev_only', type_=_KEYS))
    rows = await session.execute(
        statement, {**_list_params(project, params, kind, after, only), 'ev_limit': limit}
    )
    return [
        EventRow(r.entity_key, r.entity_id, r.kind, r.start_local, r.end_local, r.place_label)
        for r in rows
    ]


async def event_total(
    session: AsyncSession,
    project: uuid.UUID,
    where: Sequence[str],
    params: Mapping[str, Any],
    *,
    kind: str | None,
    only: Sequence[int] | None = None,
) -> tuple[int, bool]:
    """How many events the list holds, stopping at :data:`CAP`; and whether it stopped."""
    sql = (
        'SELECT count(*) FROM (SELECT 1 FROM event_details d '  # nosec B608  constant fragments; values are bound
        'JOIN entities e ON e.entity_key = d.entity_key '
        f'WHERE {_list_where(where, kind=kind, after=None, only=only)} LIMIT {CAP + 1}) t'
    )
    statement = text(sql)
    if only is not None:
        statement = statement.bindparams(bindparam('ev_only', type_=_KEYS))
    n = int(
        (
            await session.execute(statement, _list_params(project, params, kind, None, only))
        ).scalar_one()
    )
    return min(n, CAP), n > CAP


async def member_summaries(
    session: AsyncSession,
    entity_keys: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
) -> dict[int, MemberSummary]:
    """The visible photos of each entity in one statement: the count and the first photo by time."""
    if not entity_keys:
        return {}
    sql = (
        'SELECT m.entity_key, count(*) AS n, '  # nosec B608  constant fragments; values are bound
        '(array_agg(s.photo_key ORDER BY s.taken_local NULLS LAST, s.photo_key) '
        f'FILTER (WHERE {COVER_READY}))[1] AS cover '
        'FROM membership_state m JOIN photo_state s ON s.photo_key = m.subject_key '
        f"WHERE m.entity_key = ANY(:ev_keys) AND m.subject_kind = 'photo' AND {' AND '.join(where)} "
        'GROUP BY m.entity_key'
    )
    rows = await session.execute(
        text(sql).bindparams(bindparam('ev_keys', type_=_KEYS)),
        {**params, 'ev_keys': sorted(set(entity_keys))},
    )
    return {r.entity_key: MemberSummary(r.entity_key, r.n, r.cover) for r in rows}


async def event_row(
    session: AsyncSession, project: uuid.UUID, entity_id: uuid.UUID
) -> EventRow | None:
    """The event or trip with this wire id (``uq_entities_entity_id``), ``None`` when the library
    holds none."""
    row = (
        await session.execute(
            text(
                'SELECT d.entity_key, e.entity_id, e.kind, d.start_local, d.end_local, d.place_label '
                'FROM entities e JOIN event_details d ON d.entity_key = e.entity_key '
                'WHERE e.project_id = :p AND e.entity_id = :id'
            ),
            {'p': project, 'id': entity_id},
        )
    ).first()
    if row is None:
        return None
    return EventRow(
        row.entity_key, row.entity_id, row.kind, row.start_local, row.end_local, row.place_label
    )


@dataclass(frozen=True)
class DayCount:
    start_local: dt.datetime
    end_local: dt.datetime
    n: int


async def day_counts(
    session: AsyncSession, entity_key: int, where: Sequence[str], params: Mapping[str, Any]
) -> list[DayCount]:
    """The visible photos of one event per local calendar day, earliest day first, with the first and
    last time of each day."""
    sql = (
        'SELECT min(s.taken_local) AS lo, max(s.taken_local) AS hi, count(*) AS n '  # nosec B608  constant fragments; values are bound
        'FROM membership_state m JOIN photo_state s ON s.photo_key = m.subject_key '
        "WHERE m.entity_key = :ev_key AND m.subject_kind = 'photo' AND s.taken_local IS NOT NULL "
        f"AND {' AND '.join(where)} GROUP BY date_trunc('day', s.taken_local) ORDER BY 1"
    )
    rows = await session.execute(text(sql), {**params, 'ev_key': entity_key})
    return [DayCount(r.lo, r.hi, r.n) for r in rows]
