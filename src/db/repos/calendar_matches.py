"""The statements of calendar matching: which events an entry may own, how many of an event's photos fall in its
window, and the stored suggestions.

Every function takes a session inside ``project_tx`` and never commits; every read is by set, never one query per
entry or event. Indexes: the candidate events of a window by ``ix_event_details_range``
``(project_id, start_local DESC, entity_key DESC)``; the candidate entries of an event by
``ix_calendar_events_start`` (timed) and ``ix_calendar_events_date`` (all-day); an entry's matches by
``uq_calendar_matches_pair`` (it leads with the entry); an event's by ``ix_calendar_matches_event_entity_key``;
the list of matches by ``uq_calendar_matches_match_id`` (``match_id`` is a time-ordered uuid, so it is the keyset),
as are the page of the matches that hold a place reason and the rewrite of their reasons.
The photos of an event are read through the library filter's own conjuncts (``query.build``), so a hidden photo
or one a rule keeps out of view counts for nothing.
"""

from __future__ import annotations

import datetime as dt
import json
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    ARRAY,
    BigInteger,
    Date,
    DateTime,
    Text,
    Uuid,
    bindparam,
    delete,
    func,
    select,
    text,
    update,
)

from src.db.models.library_advanced import CalendarEvent, CalendarMatch, CalendarSource
from src.db.repos.entities import lock_entities
from src.db.repos.library_event_reads import EventRow
from src.db.repos.library_memory_reads import OWNING
from src.db.repos.upserts import upsert_distinct
from src.db.rowcount import rows_affected
from src.domain.calendar_matching import MAX_EVENT_DAYS, PLACE_LABEL, SKIPPED_TYPES


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())
_TIMES = ARRAY(DateTime())
SLACK_HOURS = 14
"""The widest offset of a time zone from UTC: a timed entry's UTC start is compared with a wall-clock window
within this, and the exact test follows in code."""


@dataclass(frozen=True)
class EntryWindow:
    """The fields of an entry that make its window and its place text."""

    calendar_event_key: int
    start_at: dt.datetime | None
    end_at: dt.datetime | None
    start_date: dt.date | None
    end_date: dt.date | None
    time_zone: str
    location_text: str | None
    summary: str = ''
    visibility: str = 'default'


@dataclass(frozen=True)
class Candidate:
    """An event or trip whose time span overlaps a window; ``key`` is the window's own key."""

    key: int
    entity_key: int
    place_label: str | None


@dataclass(frozen=True)
class Share:
    key: int
    entity_key: int
    inside: int
    total: int


async def entries_of(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> list[EntryWindow]:
    """The entries among ``keys`` that can own an event: not a recurring master, not of a skipped type, of a
    switched-on calendar. By the primary key."""
    if not keys:
        return []
    rows = await session.execute(
        select(
            CalendarEvent.calendar_event_key,
            CalendarEvent.start_at,
            CalendarEvent.end_at,
            CalendarEvent.start_date,
            CalendarEvent.end_date,
            CalendarEvent.time_zone,
            CalendarEvent.location_text,
            CalendarEvent.summary,
            CalendarEvent.visibility,
        )
        .join(CalendarSource, CalendarSource.source_key == CalendarEvent.source_key)
        .where(
            CalendarEvent.project_id == project,
            CalendarEvent.calendar_event_key.in_(list(keys)),
            CalendarEvent.recurrence.is_(None),
            CalendarEvent.status != 'cancelled',
            CalendarEvent.event_type.not_in(sorted(SKIPPED_TYPES)),
            CalendarSource.enabled,
        )
    )
    return [EntryWindow(*r) for r in rows]


async def keys_of(
    session: AsyncSession, project: uuid.UUID, source_key: int, external_ids: Sequence[str]
) -> list[int]:
    """The keys of these entries of one calendar, by ``uq_calendar_events_source_external``."""
    if not external_ids:
        return []
    rows = await session.execute(
        select(CalendarEvent.calendar_event_key).where(
            CalendarEvent.project_id == project,
            CalendarEvent.source_key == source_key,
            CalendarEvent.external_id.in_(list(external_ids)),
        )
    )
    return [r[0] for r in rows]


# ``lo - make_interval`` is not leakproof, so as a qual under row-level security it would not be an index
# condition (https://www.postgresql.org/docs/18/ddl-rowsecurity.html): the floor is computed in a
# MATERIALIZED CTE and the qual compares columns to it.
_CANDIDATE_EVENTS = text(
    'WITH w AS MATERIALIZED (SELECT k, lo, hi, lo - make_interval(days => :span) AS floor_from '
    'FROM unnest(:keys, :los, :his) AS u(k, lo, hi)) '
    'SELECT w.k AS key, d.entity_key, d.place_label FROM w '
    'JOIN event_details d ON d.project_id = :p AND d.start_local < w.hi '
    'AND d.start_local >= w.floor_from AND d.end_local >= w.lo'
).bindparams(
    bindparam('keys', type_=_KEYS), bindparam('los', type_=_TIMES), bindparam('his', type_=_TIMES)
)


async def candidate_events(
    session: AsyncSession,
    project: uuid.UUID,
    windows: Mapping[int, tuple[dt.datetime, dt.datetime]],
) -> list[Candidate]:
    """The events and trips that overlap each window (the keys of ``windows`` name them), by
    ``ix_event_details_range``; one that lasts more than :data:`MAX_EVENT_DAYS` is not a candidate."""
    if not windows:
        return []
    keys = list(windows)
    rows = await session.execute(
        _CANDIDATE_EVENTS,
        {
            'keys': keys,
            'los': [windows[k][0] for k in keys],
            'his': [windows[k][1] for k in keys],
            'p': project,
            'span': MAX_EVENT_DAYS,
        },
    )
    return [Candidate(r.key, r.entity_key, r.place_label) for r in rows]


# Each bound is computed in Python (:func:`entry_bounds`) so each test is a column against a value of
# the ``unnest``: under row-level security a join qual holding ``AT TIME ZONE`` or interval arithmetic is
# not leakproof, cannot be an index condition below the policy, and read every entry of the project
# (https://www.postgresql.org/docs/18/ddl-rowsecurity.html).
_CANDIDATE_ENTRIES = text(
    'SELECT DISTINCT e.calendar_event_key '
    'FROM unnest(:at_los, :at_his, :day_los, :day_his) AS w(at_lo, at_hi, day_lo, day_hi) '
    'JOIN calendar_events e ON e.project_id = :p AND e.recurrence IS NULL '
    "AND e.status <> 'cancelled' AND e.event_type <> ALL(:skipped) AND ("
    '(e.start_at >= w.at_lo AND e.start_at < w.at_hi) '
    'OR (e.start_date >= w.day_lo AND e.start_date <= w.day_hi)) '
    'JOIN calendar_sources s ON s.source_key = e.source_key AND s.enabled'
).bindparams(
    bindparam('at_los', type_=ARRAY(DateTime(timezone=True))),
    bindparam('at_his', type_=ARRAY(DateTime(timezone=True))),
    bindparam('day_los', type_=ARRAY(Date())),
    bindparam('day_his', type_=ARRAY(Date())),
    bindparam('skipped', type_=ARRAY(Text())),
)


def _wall_utc(t: dt.datetime) -> dt.datetime:
    """``t`` as the ``timestamp`` the statement compared: a naive time as it is, an aware one in UTC."""
    return t if t.tzinfo is None else t.astimezone(dt.UTC).replace(tzinfo=None)


def entry_bounds(spans: Sequence[tuple[dt.datetime, dt.datetime]]) -> dict[str, list[Any]]:
    """The bounds of each span (wall-clock times): a timed entry starts within :data:`MAX_EVENT_DAYS`
    before it and a time zone's slack around it, read as UTC; an all-day one on a day from
    :data:`MAX_EVENT_DAYS` before its start to the day of its end."""
    reach = dt.timedelta(days=MAX_EVENT_DAYS, hours=SLACK_HOURS)
    slack = dt.timedelta(hours=SLACK_HOURS)
    los, his = [_wall_utc(s[0]) for s in spans], [_wall_utc(s[1]) for s in spans]
    return {
        'at_los': [(lo - reach).replace(tzinfo=dt.UTC) for lo in los],
        'at_his': [(hi + slack).replace(tzinfo=dt.UTC) for hi in his],
        'day_los': [(lo - dt.timedelta(days=MAX_EVENT_DAYS)).date() for lo in los],
        'day_his': [hi.date() for hi in his],
    }


async def candidate_entries(
    session: AsyncSession,
    project: uuid.UUID,
    spans: Sequence[tuple[dt.datetime, dt.datetime]],
) -> list[int]:
    """The keys of the entries that may overlap any of these event spans: timed ones by
    ``ix_calendar_events_start``, all-day ones by ``ix_calendar_events_date``, within :data:`MAX_EVENT_DAYS`
    and a time zone's slack of the span (the exact test is the caller's)."""
    if not spans:
        return []
    rows = await session.execute(
        _CANDIDATE_ENTRIES,
        {**entry_bounds(spans), 'p': project, 'skipped': sorted(SKIPPED_TYPES)},
    )
    return [r[0] for r in rows]


async def event_spans(
    session: AsyncSession, project: uuid.UUID, entity_keys: Sequence[int]
) -> dict[int, tuple[dt.datetime, dt.datetime, str | None]]:
    """``{entity_key: (start_local, end_local, place_label)}`` of these events, by the primary key."""
    if not entity_keys:
        return {}
    rows = await session.execute(
        text(
            'SELECT entity_key, start_local, end_local, place_label FROM event_details '
            'WHERE project_id = :p AND entity_key = ANY(:keys)'
        ).bindparams(bindparam('keys', type_=_KEYS)),
        {'p': project, 'keys': sorted(set(entity_keys))},
    )
    return {r.entity_key: (r.start_local, r.end_local, r.place_label) for r in rows}


def shares_statement(where: Sequence[str]) -> Any:
    """The statement :func:`shares` sends over the library filter's conjuncts ``where`` (the plan test reads
    its plan): the members of an event by the primary key of ``membership_state``, their photos by
    ``photo_state``'s."""
    sql = (
        'SELECT p.k AS key, p.ev AS entity_key, '  # nosec B608  constant fragments; values are bound
        'count(*) FILTER (WHERE s.taken_local >= p.lo AND s.taken_local < p.hi) AS inside, '
        'count(*) AS total '
        'FROM unnest(:ks, :evs, :los, :his) AS p(k, ev, lo, hi) '
        'JOIN membership_state m ON m.entity_key = p.ev '
        "AND m.subject_kind = 'photo' JOIN photo_state s ON s.photo_key = m.subject_key "
        f'WHERE {" AND ".join(where)} GROUP BY p.k, p.ev'
    )
    return text(sql).bindparams(
        bindparam('ks', type_=_KEYS),
        bindparam('evs', type_=_KEYS),
        bindparam('los', type_=_TIMES),
        bindparam('his', type_=_TIMES),
    )


async def shares(
    session: AsyncSession,
    pairs: Sequence[tuple[int, int, dt.datetime, dt.datetime]],
    where: Sequence[str],
    params: Mapping[str, Any],
) -> list[Share]:
    """For each ``(key, entity_key, lo, hi)`` the visible photos of the event and how many were taken in
    ``[lo, hi)``."""
    if not pairs:
        return []
    rows = await session.execute(
        shares_statement(where),
        {
            **params,
            'ks': [p[0] for p in pairs],
            'evs': [p[1] for p in pairs],
            'los': [p[2] for p in pairs],
            'his': [p[3] for p in pairs],
        },
    )
    return [Share(r.key, r.entity_key, r.inside, r.total) for r in rows]


NAMED_PEOPLE_LIMIT = 2_000
"""The people whose names an entry's title is read against: the ones with most photos."""
_NAMED_PEOPLE = text(
    'SELECT entity_key, name FROM entity_state '
    "WHERE project_id = :p AND kind = 'person' AND name IS NOT NULL AND merged_into IS NULL "
    'AND NOT hidden AND entity_key <> ALL(:exclude) '
    'ORDER BY member_count DESC, entity_key LIMIT :limit'
).bindparams(bindparam('exclude', type_=_KEYS))


async def named_people(
    session: AsyncSession, project: uuid.UUID, exclude: Sequence[int]
) -> dict[int, str]:
    """``{person key: name}`` of the named, shown, live people that are not in ``exclude`` (the people an
    exclusion rule names), most photos first, at most :data:`NAMED_PEOPLE_LIMIT`; by ``ix_entity_state_list``
    ``(project_id, kind, member_count DESC, entity_key)``."""
    rows = await session.execute(
        _NAMED_PEOPLE,
        {'p': project, 'exclude': sorted(set(exclude)), 'limit': NAMED_PEOPLE_LIMIT},
    )
    return {r.entity_key: r.name for r in rows}


def people_present_statement(where: Sequence[str]) -> Any:
    """The statement :func:`people_present` sends over the library filter's conjuncts ``where`` (the plan test
    reads its plan): for each ``(entry, event, window, person)`` whether a face assigned or confirmed to the
    person is on a visible photo of the event taken inside the window. The photos come by the primary key of
    ``membership_state`` and ``photo_state``, the faces by ``ix_faces_photo_key``, their state by its primary key."""
    sql = (
        'SELECT p.k AS key, p.ev AS entity_key, p.person '  # nosec B608  constant fragments; values are bound
        'FROM unnest(:ks, :evs, :los, :his, :persons) AS p(k, ev, lo, hi, person) WHERE EXISTS ('
        'SELECT 1 FROM membership_state m JOIN photo_state s ON s.photo_key = m.subject_key '
        'JOIN faces f ON f.photo_key = s.photo_key '
        'JOIN face_state fs ON fs.face_key = f.face_key '
        "WHERE m.entity_key = p.ev AND m.subject_kind = 'photo' "
        'AND fs.person_entity_key = p.person AND fs.person_state = ANY(:owning) '
        f'AND s.taken_local >= p.lo AND s.taken_local < p.hi AND {" AND ".join(where)})'
    )
    return text(sql).bindparams(
        bindparam('ks', type_=_KEYS),
        bindparam('evs', type_=_KEYS),
        bindparam('los', type_=_TIMES),
        bindparam('his', type_=_TIMES),
        bindparam('persons', type_=_KEYS),
        bindparam('owning', type_=ARRAY(Text())),
    )


async def people_present(
    session: AsyncSession,
    rows: Sequence[tuple[int, int, dt.datetime, dt.datetime, int]],
    where: Sequence[str],
    params: Mapping[str, Any],
) -> set[tuple[int, int, int]]:
    """Of these ``(key, entity_key, lo, hi, person)`` rows, the ``(key, entity_key, person)`` of the ones whose
    person is on a photo of the event inside ``[lo, hi)``, in one read."""
    if not rows:
        return set()
    found = await session.execute(
        people_present_statement(where),
        {
            **params,
            'ks': [r[0] for r in rows],
            'evs': [r[1] for r in rows],
            'los': [r[2] for r in rows],
            'his': [r[3] for r in rows],
            'persons': [r[4] for r in rows],
            'owning': list(OWNING),
        },
    )
    return {(r.key, r.entity_key, r.person) for r in found}


_AUTO_ACCEPT = text(
    "UPDATE calendar_matches m SET state = 'accepted', decided_by = 'auto', decided_at = now() "
    'FROM calendar_events e JOIN calendar_sources s ON s.source_key = e.source_key '
    "WHERE m.project_id = :p AND m.state = 'suggested' AND m.calendar_event_key = ANY(:keys) "
    'AND e.calendar_event_key = m.calendar_event_key AND s.enabled '
    'AND s.auto_accept_min_score IS NOT NULL AND m.score >= s.auto_accept_min_score'
).bindparams(bindparam('keys', type_=_KEYS))
_ALBUM_LIMITS = text(
    'SELECT DISTINCT s.source_key, s.auto_album_min_photos FROM calendar_events e '
    'JOIN calendar_sources s ON s.source_key = e.source_key '
    'WHERE e.project_id = :p AND e.calendar_event_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=_KEYS))


async def auto_accept(session: AsyncSession, project: uuid.UUID, entry_keys: Sequence[int]) -> int:
    """Accept, for the calendars whose person switched it on (``auto_accept_min_score`` set), the ``suggested``
    matches of these entries that score at least that; one statement, by ``uq_calendar_matches_pair`` and the
    primary keys of the entries and the calendars. A match not ``suggested`` (a person's decision) is never
    touched, and a calendar with the switch off (the default) accepts nothing. Returns the matches accepted."""
    if not entry_keys:
        return 0
    result = await session.execute(
        _AUTO_ACCEPT.execution_options(preserve_rowcount=True),
        {'p': project, 'keys': sorted(set(entry_keys))},
    )
    return rows_affected(result)


async def album_limits(
    session: AsyncSession, project: uuid.UUID, entry_keys: Sequence[int]
) -> dict[int, int | None]:
    """``{source_key: auto_album_min_photos}`` of the calendars these entries belong to (``None``: switched
    off), by the primary keys of the entries and the calendars."""
    if not entry_keys:
        return {}
    rows = await session.execute(_ALBUM_LIMITS, {'p': project, 'keys': sorted(set(entry_keys))})
    return {r.source_key: r.auto_album_min_photos for r in rows}


_TRUST_COUNTS = text(
    "SELECT e.source_key, count(*) FILTER (WHERE m.state = 'accepted') AS accepted, "
    "count(*) FILTER (WHERE m.state = 'rejected') AS rejected "
    'FROM calendar_sources s JOIN calendar_events e ON e.source_key = s.source_key '
    'JOIN calendar_matches m ON m.calendar_event_key = e.calendar_event_key '
    "WHERE s.project_id = :p AND s.account_key = :account AND m.decided_by = 'person' "
    'GROUP BY e.source_key'
)


async def trust_counts(
    session: AsyncSession, project: uuid.UUID, account_key: int
) -> dict[int, tuple[int, int]]:
    """``{source_key: (accepted, rejected)}`` of the matches a person decided (never the machine's, and never a
    match decided before ``decided_by`` was recorded) for each calendar of an account that has any: one
    statement, from the account's calendars by ``uq_calendar_sources_account_external`` to their entries by
    ``uq_calendar_events_source_external`` and their matches by ``uq_calendar_matches_pair``."""
    rows = await session.execute(_TRUST_COUNTS, {'p': project, 'account': account_key})
    return {r.source_key: (r.accepted, r.rejected) for r in rows}


@dataclass(frozen=True)
class Suggestion:
    calendar_event_key: int
    event_entity_key: int
    score: float
    reasons: list[dict[str, str]]


async def upsert_suggestions(
    session: AsyncSession, project: uuid.UUID, rows: Sequence[Suggestion]
) -> int:
    """Store each suggestion as ``suggested``; a pair a person already accepted or rejected is left exactly
    as it is, and a suggested one takes the new score and reasons."""
    return await upsert_distinct(
        session,
        CalendarMatch,
        [
            {
                'project_id': project,
                'calendar_event_key': r.calendar_event_key,
                'event_entity_key': r.event_entity_key,
                'score': r.score,
                'reasons': r.reasons,
                'state': 'suggested',
            }
            for r in rows
        ],
        key=('calendar_event_key', 'event_entity_key'),
        guard=lambda table, _excluded: table.c.state == 'suggested',
    )


async def drop_stale(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    entry_keys: Sequence[int] = (),
    event_keys: Sequence[int] = (),
    kept: Sequence[tuple[int, int]],
) -> int:
    """Delete the ``suggested`` matches of these entries (by ``uq_calendar_matches_pair``) or of these events (by
    ``ix_calendar_matches_event_entity_key``) that are not among ``kept``: the share or the entry changed. An
    accepted or rejected match is a person's and is never deleted here."""
    if not entry_keys and not event_keys:
        return 0
    scope = (
        CalendarMatch.calendar_event_key.in_(list(entry_keys))
        if entry_keys
        else CalendarMatch.event_entity_key.in_(list(event_keys))
    )
    stale = delete(CalendarMatch).where(
        CalendarMatch.project_id == project, CalendarMatch.state == 'suggested', scope
    )
    if kept:
        stale = stale.where(
            text(
                '(calendar_event_key, event_entity_key) NOT IN (SELECT * FROM unnest(:a, :b))'
            ).bindparams(
                bindparam('a', [k[0] for k in kept], type_=_KEYS),
                bindparam('b', [k[1] for k in kept], type_=_KEYS),
            )
        )
    result = await session.execute(stale.execution_options(preserve_rowcount=True))
    return rows_affected(result)


@dataclass(frozen=True)
class MatchRow:
    match_id: uuid.UUID
    state: str
    score: float
    reasons: list[dict[str, str]]
    calendar_event_key: int
    event_entity_key: int
    decided_by: str | None


_MATCH = (
    CalendarMatch.match_id,
    CalendarMatch.state,
    CalendarMatch.score,
    CalendarMatch.reasons,
    CalendarMatch.calendar_event_key,
    CalendarMatch.event_entity_key,
    CalendarMatch.decided_by,
)


async def matches_page(
    session: AsyncSession,
    project: uuid.UUID,
    state: str,
    after: uuid.UUID | None,
    limit: int,
) -> list[MatchRow]:
    """Up to ``limit`` matches of a state, newest first (``match_id`` is time-ordered), past ``after``, by
    ``uq_calendar_matches_match_id``."""
    statement = select(*_MATCH).where(
        CalendarMatch.project_id == project, CalendarMatch.state == state
    )
    if after is not None:
        statement = statement.where(CalendarMatch.match_id < after)
    rows = await session.execute(statement.order_by(CalendarMatch.match_id.desc()).limit(limit))
    return [MatchRow(*r) for r in rows]


async def matches_total(session: AsyncSession, project: uuid.UUID, state: str, cap: int) -> int:
    """How many matches of a state, counted to ``cap + 1``."""
    inner = (
        select(CalendarMatch.match_key)
        .where(CalendarMatch.project_id == project, CalendarMatch.state == state)
        .limit(cap + 1)
        .subquery()
    )
    return int((await session.execute(select(func.count()).select_from(inner))).scalar_one())


async def match_by_id(
    session: AsyncSession, project: uuid.UUID, match_id: uuid.UUID
) -> MatchRow | None:
    """One match by its wire id, by ``uq_calendar_matches_match_id``."""
    found = (
        await session.execute(
            select(*_MATCH).where(
                CalendarMatch.project_id == project, CalendarMatch.match_id == match_id
            )
        )
    ).first()
    return None if found is None else MatchRow(*found)


async def lock_event(session: AsyncSession, event_entity_key: int) -> bool:
    """Take the event's row lock (``FOR NO KEY UPDATE``, rank 4) before a person writes a match on it, so
    an events run that deletes the event waits for the write or the write waits for the delete; ``False``
    when the event is gone."""
    return bool(await lock_entities(session, [event_entity_key]))


async def set_state(
    session: AsyncSession, project: uuid.UUID, match_id: uuid.UUID, state: str
) -> bool:
    """A person's decision on a match, by ``uq_calendar_matches_match_id``; it records who decided and when.
    ``False`` when the match row is gone (a stale-match drop or an events run deleted it)."""
    done = await session.execute(
        update(CalendarMatch)
        .where(CalendarMatch.project_id == project, CalendarMatch.match_id == match_id)
        .values(state=state, decided_by='person', decided_at=func.now())
    )
    return rows_affected(done) > 0


async def event_rows(
    session: AsyncSession, project: uuid.UUID, entity_keys: Sequence[int]
) -> dict[int, EventRow]:
    """The events or trips with these keys as the lists serve them, by the primary key of ``event_details``."""
    if not entity_keys:
        return {}
    rows = await session.execute(
        text(
            'SELECT d.entity_key, e.entity_id, e.kind, d.start_local, d.end_local, d.place_label '
            'FROM event_details d JOIN entities e ON e.entity_key = d.entity_key '
            'WHERE d.project_id = :p AND d.entity_key = ANY(:keys)'
        ).bindparams(bindparam('keys', type_=_KEYS)),
        {'p': project, 'keys': sorted(set(entity_keys))},
    )
    return {
        r.entity_key: EventRow(
            r.entity_key, r.entity_id, r.kind, r.start_local, r.end_local, r.place_label
        )
        for r in rows
    }


_REFS = text(
    'SELECT DISTINCT ON (m.event_entity_key) m.event_entity_key, m.state, c.summary, c.visibility, '
    'c.calendar_event_id, m.match_id '
    'FROM calendar_matches m JOIN calendar_events c ON c.calendar_event_key = m.calendar_event_key '
    "WHERE m.event_entity_key = ANY(:keys) AND m.state <> 'rejected' "
    "ORDER BY m.event_entity_key, (m.state = 'accepted') DESC, m.score DESC, m.match_key"
).bindparams(bindparam('keys', type_=_KEYS))


@dataclass(frozen=True)
class MatchRef:
    entity_key: int
    state: str
    summary: str
    visibility: str
    calendar_event_id: uuid.UUID
    match_id: uuid.UUID


async def refs_of(session: AsyncSession, entity_keys: Sequence[int]) -> dict[int, MatchRef]:
    """The match each event shows on its card, in one read by ``ix_calendar_matches_event_entity_key``: its
    accepted entry, else the best suggested one; a rejected one is never shown."""
    if not entity_keys:
        return {}
    rows = await session.execute(_REFS, {'keys': sorted(set(entity_keys))})
    return {
        r.event_entity_key: MatchRef(
            r.event_entity_key,
            r.state,
            r.summary,
            r.visibility,
            r.calendar_event_id,
            r.match_id,
        )
        for r in rows
    }


@dataclass(frozen=True)
class PlaceReasons:
    """The reasons of a match that holds a place reason, and the label of its event as it is now."""

    match_id: uuid.UUID
    reasons: list[dict[str, str]]
    place_label: str | None


_PLACE_REASONS = text(
    'SELECT m.match_id, m.reasons, d.place_label FROM calendar_matches m '
    'LEFT JOIN event_details d ON d.entity_key = m.event_entity_key '
    'WHERE m.project_id = :p AND m.match_id > :after AND m.reasons @> CAST(:held AS jsonb) '
    'ORDER BY m.match_id LIMIT :limit'
)


async def place_reasons(
    session: AsyncSession, project: uuid.UUID, after: uuid.UUID | None, limit: int
) -> list[PlaceReasons]:
    """The next ``limit`` matches after ``after`` that hold a place reason, in any state."""
    rows = await session.execute(
        _PLACE_REASONS,
        {
            'p': project,
            'after': after or uuid.UUID(int=0),
            'held': json.dumps([{'label': PLACE_LABEL}]),
            'limit': limit,
        },
    )
    return [PlaceReasons(r.match_id, r.reasons, r.place_label) for r in rows]


_SET_REASONS = text(
    'UPDATE calendar_matches m SET reasons = CAST(w.reasons AS jsonb) '
    'FROM unnest(:ids, :reasons) AS w(match_id, reasons) WHERE m.project_id = :p AND m.match_id = w.match_id'
).bindparams(bindparam('ids', type_=ARRAY(Uuid())), bindparam('reasons', type_=ARRAY(Text())))


async def set_reasons(
    session: AsyncSession, project: uuid.UUID, reasons: Mapping[uuid.UUID, list[dict[str, str]]]
) -> None:
    """Write the reasons of these matches; their state and score stay."""
    if reasons:
        await session.execute(
            _SET_REASONS,
            {
                'p': project,
                'ids': list(reasons),
                'reasons': [json.dumps(r) for r in reasons.values()],
            },
        )
