"""The set reads of the memories knowledge graph's stages and triggers (``knowledge_graph_plan.md`` section 9).

Every function takes a session already inside ``project_tx``. Reads are by set or by keyset, never one statement per
row. The statement and the index each uses:

* G1 :func:`presence_chunk`: the next events of the project by ``event_details`` primary key, their shown photos by the
  primary key of ``membership_state`` and ``photo_state``, the faces of those photos by ``ix_faces_photo_key``, and
  the primary keys of ``face_state`` and ``entity_state``: one statement per chunk, no per-row subplan.
* G5 :func:`located_cells`: the located photos by local day, 100 m cell and gazetteer place (the partial index
  ``ix_photo_state_located_taken`` and the primary key of ``photo_places``).
* G6 :func:`neighbours_in_time`: per event with no located photo, the located photo just before and just after it
  (two bounded probes of the same index).
* G7 :func:`event_places_chunk`: per event of a keyset chunk, its located photos per gazetteer place (the primary keys of
  ``membership_state`` and ``photo_places``).
* G22 :func:`trip_places`: per trip, the gazetteer places its events are at and how many (the title place of a trip).
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from sqlalchemy import ARRAY, BigInteger, DateTime, Text, bindparam, text
from sqlalchemy.dialects.postgresql import UUID

from src.db.queries.library_filter.visibility import visibility_clause
from src.db.repos.library_memory_person_reads import OWNING
from src.domain.graph_groups import Presence
from src.domain.graph_people import PresenceRow
from src.domain.graph_places import (
    GAZETTEER_KINDS,
    NIGHT_FROM_HOUR,
    NIGHT_TO_HOUR,
    Cell,
    EventPlaces,
    Neighbour,
    Neighbours,
    PlaceCount,
    PlaceIds,
)
from src.domain.graph_trips import TripPlace


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

MAX_EVENTS: Final = 5_000
"""The most events one presence chunk may read (a chunk of the build is 2,000)."""

# G1: per event of the chunk, one row per shown photo that holds an owning face of a live, visible person, with the
# persons in it and the event's shown-photo count; an event with no such photo comes back as one row without a photo.
# ``visibility_clause('default')`` is a constant over ``photo_state s`` (no trashed, hidden, archived or locked photo).
# Only the event page names the project: every later table is joined by a key of its own (an event's, a photo's, a
# face's), which belongs to one project, and row-level security keeps the rest out. A ``project_id = :p`` beside the
# key is a second access path the planner may take, and for a library the statistics do not know yet (an import
# smaller than autovacuum's analyse threshold of a table full of other libraries) it estimates the project at one
# row and scans the project's rows once per row of the join; a key is the only path left.
PRESENCE_SQL = text(
    'WITH ev AS (SELECT d.entity_key, d.start_local, d.end_local FROM event_details d '  # nosec B608  constant fragments; values are bound
    'JOIN entities en ON en.entity_key = d.entity_key '
    "WHERE d.project_id = :p AND d.entity_key > :after AND en.kind = 'event' "
    'ORDER BY d.entity_key LIMIT :n), '
    'shown AS (SELECT ev.entity_key AS event_key, m.subject_key AS photo_key, '
    'count(*) OVER (PARTITION BY ev.entity_key) AS n_shown '
    'FROM ev JOIN membership_state m ON m.entity_key = ev.entity_key '
    "AND m.subject_kind = 'photo' "
    'JOIN photo_state s ON s.photo_key = m.subject_key '
    f'WHERE {visibility_clause("default")}), '
    'who AS (SELECT sh.event_key, sh.photo_key, sh.n_shown, '
    'array_agg(DISTINCT fs.person_entity_key) AS persons '
    'FROM shown sh JOIN faces f ON f.photo_key = sh.photo_key '
    'JOIN face_state fs ON fs.face_key = f.face_key AND fs.person_state = ANY(:owning) '
    'JOIN entity_state es ON es.entity_key = fs.person_entity_key '
    "AND es.kind = 'person' AND es.merged_into IS NULL AND NOT es.hidden "
    'GROUP BY sh.event_key, sh.photo_key, sh.n_shown) '
    'SELECT ev.entity_key AS event_key, ev.start_local, ev.end_local, w.n_shown, w.photo_key, '
    'w.persons FROM ev LEFT JOIN who w ON w.event_key = ev.entity_key '
    'ORDER BY ev.entity_key, w.photo_key'
)


async def presence_chunk(
    session: AsyncSession, project: uuid.UUID, after_key: int, limit: int
) -> list[PresenceRow]:
    """The presence rows of the next ``limit`` events after ``after_key`` (keyset on the event key), in event order.
    Continue from the last event key of a page that holds ``limit`` events; fewer is the end.

    Raises:
        ValueError: ``limit`` is not 1 to :data:`MAX_EVENTS`.
    """
    if not 1 <= limit <= MAX_EVENTS:
        msg = f'limit must be 1 to {MAX_EVENTS}, not {limit}'
        raise ValueError(msg)
    rows = await session.execute(
        PRESENCE_SQL, {'p': project, 'after': after_key, 'n': limit, 'owning': list(OWNING)}
    )
    return [
        PresenceRow(
            int(r.event_key),
            r.start_local,
            r.end_local,
            None if r.n_shown is None else int(r.n_shown),
            None if r.photo_key is None else int(r.photo_key),
            tuple(int(p) for p in r.persons or ()),
        )
        for r in rows
    ]


_KEYS = ARRAY(BigInteger())

# The events of a holidays chunk: kind ``event`` only (a trip is not a celebrating occasion), in key order after
# ``:after``, by the ``event_details`` primary key; the local span of each.
EVENT_SPANS_SQL = text(
    """SELECT d.entity_key, d.start_local, d.end_local
FROM event_details d JOIN entities e ON e.entity_key = d.entity_key
WHERE d.project_id = :p AND e.kind = 'event' AND d.entity_key > :after
ORDER BY d.entity_key LIMIT :n"""
).bindparams(bindparam('p', type_=UUID(as_uuid=True)))

# The persons present at the events: ``present_at`` rows read through ``ix_entity_relations_dst`` (dst = event).
PRESENT_SQL = text(
    """SELECT r.dst_key AS event_key, r.src_key AS person_key
FROM entity_relations r
WHERE r.project_id = :p AND r.relation = 'present_at' AND r.dst_key = ANY(:events)"""
).bindparams(bindparam('p', type_=UUID(as_uuid=True)), bindparam('events', type_=_KEYS))


class EventSpan(NamedTuple):
    entity_key: int
    start_local: dt.datetime
    end_local: dt.datetime


async def event_spans_chunk(
    session: AsyncSession, project: uuid.UUID, after: int, limit: int
) -> list[EventSpan]:
    """The next ``limit`` events after the key ``after``, in key order: their local start and end. An empty list is
    the end. ``limit`` is bounded by :data:`MAX_EVENTS`."""
    if not 1 <= limit <= MAX_EVENTS:
        msg = f'limit must be 1 to {MAX_EVENTS}, not {limit}'
        raise ValueError(msg)
    rows = await session.execute(EVENT_SPANS_SQL, {'p': project, 'after': after, 'n': limit})
    return [EventSpan(r.entity_key, r.start_local, r.end_local) for r in rows]


async def present_persons(
    session: AsyncSession, project: uuid.UUID, event_keys: Sequence[int]
) -> dict[int, list[int]]:
    """The persons present at each of the events, in one statement (``ix_entity_relations_dst``)."""
    if not event_keys:
        return {}
    if len(event_keys) > MAX_EVENTS:
        msg = f'at most {MAX_EVENTS} events at a time, not {len(event_keys)}'
        raise ValueError(msg)
    rows = await session.execute(PRESENT_SQL, {'p': project, 'events': sorted(set(event_keys))})
    present: dict[int, list[int]] = {}
    for r in rows:
        present.setdefault(r.event_key, []).append(r.person_key)
    return present


# G5: the located photos of the library grouped by local day, 100 m cell (three decimals) and gazetteer place, with the
# photos and the night photos of each group: the rows are bounded by days times cells, whatever the photo count. The
# partial index ``ix_photo_state_located_taken`` holds the located photos; ``photo_places`` is read by its primary key.
CELLS_SQL = text(
    'SELECT s.taken_local::date AS day, round(s.lat::numeric, 3) AS lat, round(s.lon::numeric, 3) AS lon, '  # nosec B608  constant fragments; values are bound
    'pp.geonames_id, pp.admin1, pp.country_code, count(*) AS photos, '
    'count(*) FILTER (WHERE extract(hour FROM s.taken_local) >= :night_from '
    'OR extract(hour FROM s.taken_local) < :night_to) AS night '
    'FROM photo_state s LEFT JOIN photo_places pp ON pp.photo_key = s.photo_key AND pp.project_id = :p '
    f'WHERE s.project_id = :p AND s.lat IS NOT NULL AND s.taken_local IS NOT NULL AND {visibility_clause("default")} '
    'GROUP BY 1, 2, 3, 4, 5, 6 ORDER BY 1, 2, 3, 4, 5, 6'
)

# G6: per event with no located photo, the located photo just before its start and the one just after its end, each
# within the window; two bounded probes of ``ix_photo_state_located_taken`` per event, with the photo's place
NEIGHBOURS_SQL = text(
    'SELECT e.k AS event_key, '  # nosec B608  constant fragments; values are bound
    'b.taken_local AS before_at, b.lat AS before_lat, b.lon AS before_lon, b.geonames_id AS before_geonames, '
    'b.admin1 AS before_admin1, b.country_code AS before_country, '
    'a.taken_local AS after_at, a.lat AS after_lat, a.lon AS after_lon, a.geonames_id AS after_geonames, '
    'a.admin1 AS after_admin1, a.country_code AS after_country '
    'FROM unnest(CAST(:keys AS bigint[]), CAST(:starts AS timestamp[]), CAST(:ends AS timestamp[]), CAST(:lows AS timestamp[]), CAST(:highs AS timestamp[])) AS e(k, t0, t1, lo, hi) '
    'LEFT JOIN LATERAL (SELECT s.taken_local, s.lat, s.lon, pp.geonames_id, pp.admin1, pp.country_code '
    'FROM photo_state s LEFT JOIN photo_places pp ON pp.photo_key = s.photo_key AND pp.project_id = :p '
    'WHERE s.project_id = :p AND s.lat IS NOT NULL AND s.taken_local < e.t0 '
    'AND s.taken_local >= e.lo '
    f'AND {visibility_clause("default")} ORDER BY s.taken_local DESC, s.photo_key DESC LIMIT 1) b ON true '
    'LEFT JOIN LATERAL (SELECT s.taken_local, s.lat, s.lon, pp.geonames_id, pp.admin1, pp.country_code '
    'FROM photo_state s LEFT JOIN photo_places pp ON pp.photo_key = s.photo_key AND pp.project_id = :p '
    'WHERE s.project_id = :p AND s.lat IS NOT NULL AND s.taken_local > e.t1 '
    'AND s.taken_local <= e.hi '
    f'AND {visibility_clause("default")} ORDER BY s.taken_local, s.photo_key LIMIT 1) a ON true'
).bindparams(
    bindparam('starts', type_=ARRAY(DateTime())),
    bindparam('ends', type_=ARRAY(DateTime())),
    bindparam('lows', type_=ARRAY(DateTime())),
    bindparam('highs', type_=ARRAY(DateTime())),
)

# G7: the next events by primary key, each with the count of its shown located photos per gazetteer place; an event
# with no located photo comes back as one row with a zero count. The photos are counted in a LATERAL aggregate per event
# and each photo's place is a LATERAL with a LIMIT, neither of which the planner flattens into a join: it otherwise
# reads every located photo of the library for one chunk of events, or, on a library it has no statistics for, counts the
# whole chunk again for each event. ``membership_state``, ``photo_state`` and ``photo_places`` are read by key.
EVENT_PLACES_SQL = text(
    'WITH ev AS (SELECT d.entity_key, d.start_local, d.end_local, d.centre_lat, d.centre_lon '  # nosec B608  constant fragments; values are bound
    'FROM event_details d JOIN entities en ON en.entity_key = d.entity_key '
    "WHERE d.project_id = :p AND d.entity_key > :after AND en.kind = 'event' "
    'ORDER BY d.entity_key LIMIT :n) '
    'SELECT ev.entity_key AS event_key, ev.start_local, ev.end_local, ev.centre_lat, ev.centre_lon, '
    't.geonames_id, t.admin1, t.country_code, coalesce(t.photos, 0) AS photos '
    'FROM ev LEFT JOIN LATERAL (SELECT l.geonames_id, l.admin1, l.country_code, count(*) AS photos '
    'FROM membership_state m '
    'CROSS JOIN LATERAL (SELECT pp.geonames_id, pp.admin1, pp.country_code FROM photo_state s '
    'LEFT JOIN photo_places pp ON pp.photo_key = s.photo_key AND pp.project_id = :p '
    f'WHERE s.photo_key = m.subject_key AND s.lat IS NOT NULL AND {visibility_clause("default")} LIMIT 1) l '
    "WHERE m.entity_key = ev.entity_key AND m.subject_kind = 'photo' "
    'GROUP BY l.geonames_id, l.admin1, l.country_code) t ON true '
    'ORDER BY ev.entity_key, t.geonames_id, t.admin1, t.country_code'
)


async def located_cells(session: AsyncSession, project: uuid.UUID) -> list[Cell]:
    """G5: the library's located, shown photos as :class:`~src.domain.graph_places.Cell` rows (one per local day,
    100 m cell and gazetteer place), oldest first."""
    rows = await session.execute(
        CELLS_SQL,
        {'p': project, 'night_from': NIGHT_FROM_HOUR, 'night_to': NIGHT_TO_HOUR},
    )
    return [
        Cell(
            r.day,
            float(r.lat),
            float(r.lon),
            int(r.photos),
            int(r.night),
            _ids(r.country_code, r.admin1, r.geonames_id),
        )
        for r in rows
    ]


def _ids(country: str | None, admin1: str | None, geonames_id: int | None) -> PlaceIds | None:
    if country is None and admin1 is None and geonames_id is None:
        return None
    return PlaceIds(country, admin1, geonames_id)


async def neighbours_in_time(
    session: AsyncSession,
    project: uuid.UUID,
    events: Sequence[tuple[int, dt.datetime, dt.datetime]],
    window_hours: int,
) -> dict[int, Neighbours]:
    """G6: for each ``(event key, start, end)`` of events with no located photo, the located photo just before the
    start and the one just after the end, each within ``window_hours``. An event with neither is absent.

    Raises:
        ValueError: more than :data:`MAX_EVENTS` events.
    """
    if len(events) > MAX_EVENTS:
        msg = f'at most {MAX_EVENTS} events at a time, not {len(events)}'
        raise ValueError(msg)
    if not events:
        return {}
    window = dt.timedelta(hours=window_hours)
    rows = await session.execute(
        NEIGHBOURS_SQL,
        {
            'p': project,
            'keys': [e[0] for e in events],
            'starts': [e[1] for e in events],
            'ends': [e[2] for e in events],
            # the window bounds are bound values, so the planner may use them as index conditions under row-level security
            'lows': [e[1] - window for e in events],
            'highs': [e[2] + window for e in events],
        },
    )
    out: dict[int, Neighbours] = {}
    for r in rows:
        before = (
            None
            if r.before_at is None
            else Neighbour(
                r.before_at,
                (r.before_lat, r.before_lon),
                _ids(r.before_country, r.before_admin1, r.before_geonames),
            )
        )
        after = (
            None
            if r.after_at is None
            else Neighbour(
                r.after_at,
                (r.after_lat, r.after_lon),
                _ids(r.after_country, r.after_admin1, r.after_geonames),
            )
        )
        if before is not None or after is not None:
            out[int(r.event_key)] = Neighbours(before, after)
    return out


async def event_places_chunk(
    session: AsyncSession, project: uuid.UUID, after_key: int, limit: int
) -> list[EventPlaces]:
    """G7: the next ``limit`` events after ``after_key`` (keyset on the event key) with how many of their shown
    photos are located and at which gazetteer place. Continue from the last key of a page of ``limit`` events.

    Raises:
        ValueError: ``limit`` is not 1 to :data:`MAX_EVENTS`.
    """
    if not 1 <= limit <= MAX_EVENTS:
        msg = f'limit must be 1 to {MAX_EVENTS}, not {limit}'
        raise ValueError(msg)
    rows = await session.execute(EVENT_PLACES_SQL, {'p': project, 'after': after_key, 'n': limit})
    counts: dict[int, list[PlaceCount]] = {}
    heads: dict[int, Any] = {}
    for r in rows:
        heads.setdefault(int(r.event_key), r)
        if r.photos:
            counts.setdefault(int(r.event_key), []).append(
                PlaceCount(_ids(r.country_code, r.admin1, r.geonames_id), int(r.photos))
            )
    return [
        EventPlaces(
            key,
            head.start_local,
            head.end_local,
            None if head.centre_lat is None else (float(head.centre_lat), float(head.centre_lon)),
            sum(c.photos for c in counts.get(key, ())),
            tuple(counts.get(key, ())),
        )
        for key, head in heads.items()
    ]


# G19: the distinct local days each person is present on, from the ``present_at`` rows of the project (the same count
# ``important_people`` reads); one row per person with a presence
PRESENCE_DAYS_SQL = text(
    'SELECT r.src_key AS person_key, count(DISTINCT r.first_at::date) AS n_days FROM entity_relations r '  # nosec B608  constant fragments; values are bound
    "WHERE r.project_id = :p AND r.relation = 'present_at' GROUP BY r.src_key ORDER BY r.src_key"
).bindparams(bindparam('p', type_=UUID(as_uuid=True)))

# G20: the stored ``with`` rows of whole sources: the next ``:n`` source keys after ``:after`` (the keyset), then every
# row of those sources (both directions of a pair are stored, so a pair is seen from each end)
WITH_PAGE_SQL = text(
    "WITH page AS (SELECT DISTINCT src_key FROM entity_relations WHERE project_id = :p AND relation = 'with' "  # nosec B608  constant fragments; values are bound
    'AND src_key > :after ORDER BY src_key LIMIT :n) '
    'SELECT r.src_key, r.dst_key, r.weight FROM entity_relations r JOIN page ON page.src_key = r.src_key '
    "WHERE r.project_id = :p AND r.relation = 'with' ORDER BY r.src_key, r.dst_key"
).bindparams(bindparam('p', type_=UUID(as_uuid=True)))

# G21: the events a set of persons are present at, with each event's local span
PRESENCE_OF_SQL = text(
    'SELECT r.src_key AS person_key, r.dst_key AS event_key, r.first_at, r.last_at '
    'FROM entity_relations r '
    "WHERE r.project_id = :p AND r.relation = 'present_at' AND r.src_key = ANY(:persons) "
    'ORDER BY r.src_key, r.dst_key'
).bindparams(bindparam('p', type_=UUID(as_uuid=True)), bindparam('persons', type_=_KEYS))


class WithEdge(NamedTuple):
    """One stored ``with`` row: the co-presence weight from one person to another."""

    src: int
    dst: int
    weight: float


async def presence_days(session: AsyncSession, project: uuid.UUID) -> dict[int, int]:
    """G19: for each person with a ``present_at`` row, the distinct local days they are present on."""
    rows = await session.execute(PRESENCE_DAYS_SQL, {'p': project})
    return {int(r.person_key): int(r.n_days) for r in rows}


async def with_page(
    session: AsyncSession, project: uuid.UUID, after_src: int, limit: int
) -> list[WithEdge]:
    """G20: the stored ``with`` rows of the next ``limit`` source persons after ``after_src``, in key order. Continue
    from the last source of a page; an empty page is the end.

    Raises:
        ValueError: ``limit`` is not 1 to :data:`MAX_EVENTS`.
    """
    if not 1 <= limit <= MAX_EVENTS:
        msg = f'limit must be 1 to {MAX_EVENTS}, not {limit}'
        raise ValueError(msg)
    rows = await session.execute(WITH_PAGE_SQL, {'p': project, 'after': after_src, 'n': limit})
    return [WithEdge(int(r.src_key), int(r.dst_key), float(r.weight)) for r in rows]


async def presence_of(
    session: AsyncSession, project: uuid.UUID, person_keys: Sequence[int]
) -> list[Presence]:
    """G21: the ``present_at`` rows of the given persons (at most :data:`MAX_EVENTS` at a time), person by person."""
    if not person_keys:
        return []
    if len(person_keys) > MAX_EVENTS:
        msg = f'at most {MAX_EVENTS} persons at a time, not {len(person_keys)}'
        raise ValueError(msg)
    rows = await session.execute(
        PRESENCE_OF_SQL, {'p': project, 'persons': sorted(set(person_keys))}
    )
    return [Presence(int(r.person_key), int(r.event_key), r.first_at, r.last_at) for r in rows]


# G22: per trip of the set, the gazetteer places its events are at and how many events are at each: the events of the
# trips by ``ix_event_details_parent_trip_key``, their ``at`` rows by the primary key of ``entity_relations``, each
# place by the primary keys of ``place_details`` and ``entities`` and its parent place through the ``within`` row of
# the same primary key. An event is at one gazetteer place at most, so the counts add up to the trip's events with a
# place fact.
TRIP_PLACES_SQL = text(
    'SELECT d.parent_trip_key AS trip_key, pd.place_key, en.machine_name AS name, up.place_key AS parent_key, '  # nosec B608  constant fragments; values are bound
    'count(DISTINCT d.entity_key) AS events '
    'FROM event_details d '
    "JOIN entity_relations r ON r.project_id = :p AND r.relation = 'at' AND r.src_key = d.entity_key "
    'JOIN place_details pd ON pd.entity_key = r.dst_key AND pd.place_kind = ANY(:kinds) '
    'JOIN entities en ON en.entity_key = pd.entity_key '
    "LEFT JOIN entity_relations w ON w.project_id = :p AND w.relation = 'within' AND w.src_key = pd.entity_key "
    'LEFT JOIN place_details up ON up.entity_key = w.dst_key '
    'WHERE d.project_id = :p AND d.parent_trip_key = ANY(:trips) '
    'GROUP BY d.parent_trip_key, pd.place_key, en.machine_name, up.place_key '
    'ORDER BY d.parent_trip_key, pd.place_key'
).bindparams(bindparam('trips', type_=_KEYS), bindparam('kinds', type_=ARRAY(Text())))


async def trip_places(
    session: AsyncSession, project: uuid.UUID, trip_keys: Sequence[int]
) -> dict[int, list[TripPlace]]:
    """G22: the gazetteer places the events of each trip are at, in one statement; a trip none of whose events is at
    a place is absent.

    Raises:
        ValueError: more than :data:`MAX_EVENTS` trips.
    """
    if not trip_keys:
        return {}
    if len(trip_keys) > MAX_EVENTS:
        msg = f'at most {MAX_EVENTS} trips at a time, not {len(trip_keys)}'
        raise ValueError(msg)
    rows = await session.execute(
        TRIP_PLACES_SQL,
        {'p': project, 'trips': sorted(set(trip_keys)), 'kinds': list(GAZETTEER_KINDS)},
    )
    found: dict[int, list[TripPlace]] = {}
    for r in rows:
        found.setdefault(int(r.trip_key), []).append(
            TripPlace(r.place_key, r.name, r.parent_key, int(r.events))
        )
    return found
