"""The set reads of the graph's triggers: what the standout terms and the new memory kinds ask of the stored
relations (``knowledge_graph_plan.md`` section 9). Every function takes a session already inside ``project_tx``; reads
are by set, never one statement per row. The statement and the index each uses:

* G8 :func:`event_places`: the ``at`` rows of a set of events by the primary key of ``entity_relations``, then the
  ``within`` rows above each place (two steps, the same primary key), with the primary keys of ``place_details`` and
  ``entities``.
* G9 :func:`reunions`: per ``present_at`` or ``gathered_at`` row of the events (``ix_entity_relations_dst``) one probe
  of the same source's previous row (``ix_entity_relations_src``, newest end first, ``LIMIT 1``).
* G23 :func:`gap_medians`: the days of the given sources by ``ix_entity_relations_src``, the median gap between them.
* G10 :func:`groups_at`: the ``gathered_at`` rows of the events (``ix_entity_relations_dst``) with the primary key of
  ``group_details``; a group with an excluded member is dropped by a probe of the primary key.
* G11 :func:`occasions_at`: the ``celebrates`` and ``birthday_of`` rows of the events (the primary key, source first).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, NamedTuple

from sqlalchemy import ARRAY, BigInteger, Text, bindparam, text
from sqlalchemy.dialects.postgresql import UUID

from src.domain.graph_triggers import PlaceSight


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Collection, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

MAX_KEYS: Final = 5_000
"""The most events, persons or memories one statement is given (a chunk of the build is 2,000)."""
PRESENCE_RELATIONS: Final = ('present_at', 'gathered_at')
"""The relations a reunion is read from: a person's presence, a group's gathering."""
OCCASION_RELATIONS: Final = ('celebrates', 'birthday_of')
_KEYS = ARRAY(BigInteger())
_P = bindparam('p', type_=UUID(as_uuid=True))


def _bounded(keys: Collection[int], what: str) -> list[int]:
    if len(keys) > MAX_KEYS:
        msg = f'at most {MAX_KEYS} {what} at a time, not {len(keys)}'
        raise ValueError(msg)
    return sorted(set(keys))


# G8: for each event the places it is at (``at``) and up to two places above each (``within``: town, region, country);
# one row per (event, place, step)
EVENT_PLACES_SQL = text(
    'WITH RECURSIVE up AS ('
    'SELECT r.src_key AS event_key, r.basis, r.weight, r.dst_key AS at_key, r.dst_key AS place, 0 AS depth '
    'FROM entity_relations r '
    "WHERE r.project_id = :p AND r.relation = 'at' AND r.src_key = ANY(:keys) "
    'UNION ALL '
    'SELECT u.event_key, u.basis, u.weight, u.at_key, w.dst_key, u.depth + 1 '
    "FROM up u JOIN entity_relations w ON w.project_id = :p AND w.relation = 'within' AND w.src_key = u.place "
    'WHERE u.depth < 2) '
    'SELECT u.event_key, u.at_key, u.depth, u.basis, u.weight, d.entity_key AS place_entity, d.place_kind, '
    'd.place_key, en.machine_name AS name, d.first_seen, d.centre_lat, d.centre_lon '
    'FROM up u JOIN place_details d ON d.entity_key = u.place JOIN entities en ON en.entity_key = d.entity_key '
    'ORDER BY u.event_key, u.weight DESC, u.at_key, u.depth'
).bindparams(_P, bindparam('keys', type_=_KEYS))

# G9: the persons (or groups) of ``:rel`` at the events whose previous row ended at least ``:gap`` days before the event
# began; the previous row is one probe of ``ix_entity_relations_src`` per (source, event)
REUNIONS_SQL = text(
    'SELECT cur.src_key AS source_key, cur.dst_key AS event_key, prev.last_at AS previous_end '
    'FROM entity_relations cur '
    'JOIN LATERAL (SELECT x.last_at FROM entity_relations x WHERE x.project_id = :p AND x.relation = :rel '
    'AND x.src_key = cur.src_key AND x.last_at < cur.first_at ORDER BY x.last_at DESC LIMIT 1) prev ON true '
    'WHERE cur.project_id = :p AND cur.relation = :rel AND cur.dst_key = ANY(:events) '
    'AND cur.first_at - prev.last_at >= make_interval(days => :gap) AND cur.src_key <> ALL(:excluded) '
    'ORDER BY cur.dst_key, cur.src_key'
).bindparams(_P, bindparam('events', type_=_KEYS), bindparam('excluded', type_=_KEYS))

# G23: the median number of days between the distinct local days each source of ``:rel`` has a row on
GAP_MEDIANS_SQL = text(
    'WITH d AS (SELECT src_key, first_at::date AS day FROM entity_relations '
    'WHERE project_id = :p AND relation = :rel AND src_key = ANY(:sources) GROUP BY src_key, first_at::date), '
    'g AS (SELECT src_key, day - lag(day) OVER (PARTITION BY src_key ORDER BY day) AS gap FROM d) '
    'SELECT src_key AS source_key, '
    'percentile_cont(0.5) WITHIN GROUP (ORDER BY CAST(gap AS double precision)) AS median_gap '
    'FROM g WHERE gap IS NOT NULL GROUP BY src_key ORDER BY src_key'
).bindparams(_P, bindparam('sources', type_=_KEYS))

# G10: the groups that gathered at each event, with the group's own numbers, never a group with an excluded member
GROUPS_AT_SQL = text(
    'SELECT r.dst_key AS event_key, r.src_key AS group_key, r.weight, d.member_count, d.n_days, d.first_at, '
    'd.last_at FROM entity_relations r JOIN group_details d ON d.entity_key = r.src_key '
    "WHERE r.project_id = :p AND r.relation = 'gathered_at' AND r.dst_key = ANY(:events) "
    "AND NOT EXISTS (SELECT 1 FROM entity_relations m WHERE m.project_id = :p AND m.relation = 'member' "
    'AND m.src_key = r.src_key AND m.dst_key = ANY(:excluded)) '
    'ORDER BY r.dst_key, r.weight DESC, r.src_key'
).bindparams(_P, bindparam('events', type_=_KEYS), bindparam('excluded', type_=_KEYS))

# G11: the holidays an event celebrates and the persons whose birthday it is, never an excluded person's
OCCASIONS_AT_SQL = text(
    'SELECT r.src_key AS event_key, r.relation, r.weight FROM entity_relations r '
    'WHERE r.project_id = :p AND r.src_key = ANY(:events) AND r.relation = ANY(:relations) '
    "AND (r.relation <> 'birthday_of' OR r.dst_key <> ALL(:excluded)) "
    'ORDER BY r.src_key, r.relation, r.dst_key'
).bindparams(
    _P,
    bindparam('events', type_=_KEYS),
    bindparam('relations', type_=ARRAY(Text())),
    bindparam('excluded', type_=_KEYS),
)


class EventPlace(NamedTuple):
    """One place above or at which an event is: ``depth`` 0 is the place the event is ``at`` (``at_key``, with the
    ``weight`` of the share of the event's evidence there); 1 and 2 are the places above it."""

    event_key: int
    at_key: int
    depth: int
    weight: float
    place_entity: int
    sight: PlaceSight


class GroupAt(NamedTuple):
    event_key: int
    group_key: int
    weight: float
    member_count: int
    n_days: int
    first_at: dt.date | None
    last_at: dt.date | None


async def event_places(
    session: AsyncSession, project: uuid.UUID, event_keys: Sequence[int]
) -> dict[int, list[EventPlace]]:
    """G8: the places each event is at, each with the places above it, strongest first; an event with no ``at`` row
    is absent.

    Raises:
        ValueError: more than :data:`MAX_KEYS` events.
    """
    keys = _bounded(event_keys, 'events')
    if not keys:
        return {}
    rows = await session.execute(EVENT_PLACES_SQL, {'p': project, 'keys': keys})
    found: dict[int, list[EventPlace]] = {}
    for r in rows:
        centre = (
            None if r.centre_lat is None or r.centre_lon is None else (r.centre_lat, r.centre_lon)
        )
        sight = PlaceSight(r.place_kind, r.place_key or '', r.name, r.first_seen, centre, r.basis)
        found.setdefault(int(r.event_key), []).append(
            EventPlace(
                int(r.event_key),
                int(r.at_key),
                int(r.depth),
                float(r.weight),
                int(r.place_entity),
                sight,
            )
        )
    return found


async def reunions(
    session: AsyncSession,
    project: uuid.UUID,
    relation: str,
    event_keys: Sequence[int],
    excluded: Collection[int],
    gap_days: int,
) -> list[tuple[int, int, dt.datetime]]:
    """G9: ``(source_key, event_key, previous_end)`` of each person (``present_at``) or group (``gathered_at``) at one
    of the events whose previous row ended at least ``gap_days`` before the event began.

    Raises:
        ValueError: an unknown relation, or more than :data:`MAX_KEYS` events.
    """
    if relation not in PRESENCE_RELATIONS:
        msg = f'{relation!r} is not a relation a reunion is read from'
        raise ValueError(msg)
    keys = _bounded(event_keys, 'events')
    if not keys:
        return []
    rows = await session.execute(
        REUNIONS_SQL,
        {
            'p': project,
            'rel': relation,
            'events': keys,
            'excluded': sorted(excluded),
            'gap': gap_days,
        },
    )
    return [(int(r.source_key), int(r.event_key), r.previous_end) for r in rows]


async def gap_medians(
    session: AsyncSession, project: uuid.UUID, relation: str, source_keys: Sequence[int]
) -> dict[int, float]:
    """G23: for each person or group the median days between the local days it has a row on; one with a single day
    is absent.

    Raises:
        ValueError: an unknown relation, or more than :data:`MAX_KEYS` sources.
    """
    if relation not in PRESENCE_RELATIONS:
        msg = f'{relation!r} is not a relation a gap is read from'
        raise ValueError(msg)
    keys = _bounded(source_keys, 'sources')
    if not keys:
        return {}
    rows = await session.execute(GAP_MEDIANS_SQL, {'p': project, 'rel': relation, 'sources': keys})
    return {int(r.source_key): float(r.median_gap) for r in rows}


async def groups_at(
    session: AsyncSession, project: uuid.UUID, event_keys: Sequence[int], excluded: Collection[int]
) -> list[GroupAt]:
    """G10: the groups that gathered at each of the events, strongest first, never one with an excluded member.

    Raises:
        ValueError: more than :data:`MAX_KEYS` events.
    """
    keys = _bounded(event_keys, 'events')
    if not keys:
        return []
    rows = await session.execute(
        GROUPS_AT_SQL, {'p': project, 'events': keys, 'excluded': sorted(excluded)}
    )
    return [
        GroupAt(
            int(r.event_key),
            int(r.group_key),
            float(r.weight),
            int(r.member_count),
            int(r.n_days),
            r.first_at,
            r.last_at,
        )
        for r in rows
    ]


async def occasions_at(
    session: AsyncSession, project: uuid.UUID, event_keys: Sequence[int], excluded: Collection[int]
) -> dict[int, list[tuple[str, float]]]:
    """G11: for each event the ``(relation, weight)`` of the holidays it celebrates and the birthdays it is; an event
    with none is absent.

    Raises:
        ValueError: more than :data:`MAX_KEYS` events.
    """
    keys = _bounded(event_keys, 'events')
    if not keys:
        return {}
    rows = await session.execute(
        OCCASIONS_AT_SQL,
        {
            'p': project,
            'events': keys,
            'relations': list(OCCASION_RELATIONS),
            'excluded': sorted(excluded),
        },
    )
    found: dict[int, list[tuple[str, float]]] = {}
    for r in rows:
        found.setdefault(int(r.event_key), []).append((r.relation, float(r.weight)))
    return found
