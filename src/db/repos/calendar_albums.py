"""The statements of the albums of calendar entries.

Every function takes a session inside ``project_tx`` and never commits; every read is by set, never one query per
album or entry. The entries a rule names are read by ``uq_calendar_events_event_id``
``(project_id, calendar_event_id)``; an album by ``uq_smart_albums_calendar_event`` (K1, the idempotent upsert of an
entry's album), the suggestions and their cap by ``ix_smart_albums_state`` (K2) and an album's overrides by the
primary key of ``smart_album_overrides`` (K3). The photos an album holds are counted and pinned through the
library filter's own conjuncts, handed in by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, Boolean, Text, bindparam, delete, func, select, text

from src.config.advisory_locks import LIBRARY_CALENDAR_ALBUMS
from src.db.models.library import SmartAlbum
from src.db.models.library_advanced import CalendarEvent, CalendarSource
from src.db.models.library_memories import SmartAlbumOverride
from src.db.queries.library_filter.meanings import utility_clause
from src.db.rowcount import rows_affected
from src.domain.calendar_matching import SKIPPED_TYPES
from src.domain.calendar_words import PRIVATE_SUMMARY, PRIVATE_VISIBILITIES


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy import ColumnElement
    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())
_TEXTS = ARRAY(Text())
_LOCK = text(
    f'SELECT pg_advisory_xact_lock({LIBRARY_CALENDAR_ALBUMS}, hashtext(CAST(:project AS text)))'  # nosec B608  an int constant
)


@dataclass(frozen=True)
class EntryTimes:
    """The fields of an entry that make its window (:class:`~src.domain.calendar_albums.EntryTimes`)."""

    calendar_event_id: uuid.UUID
    start_at: dt.datetime | None
    end_at: dt.datetime | None
    start_date: dt.date | None
    end_date: dt.date | None
    time_zone: str


@dataclass(frozen=True)
class Candidate:
    """An entry an album may be made for, with the fields of its window and its title."""

    calendar_event_key: int
    calendar_event_id: uuid.UUID
    summary: str
    visibility: str
    source_key: int
    start_at: dt.datetime | None
    end_at: dt.datetime | None
    start_date: dt.date | None
    end_date: dt.date | None
    time_zone: str


@dataclass(frozen=True)
class AlbumRef:
    """The fields of an album a state change or a mode change decides on."""

    smart_album_key: int
    kind: str
    state: str
    mode: str


@dataclass(frozen=True)
class NewAlbum:
    """An album to store for an entry: ``rule`` is its JSON text."""

    calendar_event_key: int
    title: str
    rule: str
    state: str


_ENTRY = (
    CalendarEvent.calendar_event_key,
    CalendarEvent.calendar_event_id,
    CalendarEvent.summary,
    CalendarEvent.visibility,
    CalendarEvent.source_key,
    CalendarEvent.start_at,
    CalendarEvent.end_at,
    CalendarEvent.start_date,
    CalendarEvent.end_date,
    CalendarEvent.time_zone,
)


async def lock(session: AsyncSession, project: uuid.UUID) -> None:
    """Hold the library's suggestion lock to the end of the transaction."""
    await session.execute(_LOCK, {'project': project})


async def entry_times(
    session: AsyncSession, project: uuid.UUID, entry_ids: Sequence[uuid.UUID]
) -> list[EntryTimes]:
    """The entries among ``entry_ids`` (public ids), in one statement; an id no entry holds is left out."""
    if not entry_ids:
        return []
    rows = await session.execute(
        select(
            CalendarEvent.calendar_event_id,
            CalendarEvent.start_at,
            CalendarEvent.end_at,
            CalendarEvent.start_date,
            CalendarEvent.end_date,
            CalendarEvent.time_zone,
        ).where(
            CalendarEvent.project_id == project,
            CalendarEvent.calendar_event_id.in_(list(entry_ids)),
        )
    )
    return [EntryTimes(*r) for r in rows]


async def entry_by_id(
    session: AsyncSession, project: uuid.UUID, entry_id: uuid.UUID
) -> Candidate | None:
    """One entry by its public id (``uq_calendar_events_event_id``), whatever its calendar's switch."""
    row = (
        await session.execute(
            select(*_ENTRY).where(
                CalendarEvent.project_id == project, CalendarEvent.calendar_event_id == entry_id
            )
        )
    ).first()
    return None if row is None else Candidate(**row._mapping)


async def candidates(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> list[Candidate]:
    """The entries among ``keys`` that may be suggested: not a recurring master, not cancelled, not of a
    skipped type, not private, of a calendar switched on, and with no album row of any state. By the primary
    key; the album probe is ``uq_smart_albums_calendar_event``."""
    if not keys:
        return []
    has_album = (
        select(SmartAlbum.smart_album_key)
        .where(SmartAlbum.calendar_event_key == CalendarEvent.calendar_event_key)
        .exists()
    )
    rows = await session.execute(
        select(*_ENTRY)
        .join(CalendarSource, CalendarSource.source_key == CalendarEvent.source_key)
        .where(
            CalendarEvent.project_id == project,
            CalendarEvent.calendar_event_key.in_(list(keys)),
            CalendarEvent.recurrence.is_(None),
            CalendarEvent.status != 'cancelled',
            CalendarEvent.event_type.not_in(sorted(SKIPPED_TYPES)),
            CalendarEvent.visibility.not_in(sorted(PRIVATE_VISIBILITIES)),
            CalendarSource.enabled,
            ~has_album,
        )
    )
    return [Candidate(**r._mapping) for r in rows]


def counts_sql(wheres: Sequence[Sequence[str]]) -> str:
    """One statement of ``len(wheres)`` counts: row ``i`` is the number of photos that pass the conjuncts
    ``wheres[i]`` (one album's own test over ``photo_state s``), stopped at ``:cap<i>``. Each branch walks
    ``ix_photo_state_taken`` over its window."""
    return ' UNION ALL '.join(
        f'SELECT {i} AS i, (SELECT count(*) FROM (SELECT 1 FROM photo_state s '  # nosec B608  constant fragments; values are bound
        f'WHERE {" AND ".join(where)} LIMIT :cap{i}) t) AS n'
        for i, where in enumerate(wheres)
    )


async def photo_counts(
    session: AsyncSession,
    wheres: Sequence[Sequence[str]],
    caps: Sequence[int],
    params: Mapping[str, Any],
) -> list[int]:
    """How many photos each of ``wheres`` keeps, each stopped at its cap, in one statement."""
    if not wheres:
        return []
    bound = {**params, **{f'cap{i}': cap for i, cap in enumerate(caps)}}
    by_row = {int(r[0]): int(r[1]) for r in await session.execute(text(counts_sql(wheres)), bound)}
    return [by_row[i] for i in range(len(wheres))]


SUGGESTED_COUNT_SQL = (
    "SELECT count(*) FROM smart_albums WHERE project_id = :project AND state = 'suggested'"
)


async def suggested_count(session: AsyncSession, project: uuid.UUID) -> int:
    """The suggested albums that exist (K2: ``ix_smart_albums_state``)."""
    return int(
        (await session.execute(text(SUGGESTED_COUNT_SQL), {'project': project})).scalar_one()
    )


def _statement(sql: str) -> Any:
    return text(sql)


async def suggested_page(
    session: AsyncSession, sql: str, params: dict[str, Any]
) -> list[dict[str, Any]]:
    """The rows of a page of suggested albums (``suggested_albums_page_sql``)."""
    return [dict(r) for r in (await session.execute(_statement(sql), params)).mappings()]


INSERT_MANY = text(
    'INSERT INTO smart_albums (project_id, title, kind, rule, rule_version, pinned, revision, state, mode, '
    'calendar_event_key) '
    "SELECT :project, t.title, 'calendar_album', CAST(t.rule AS jsonb), :rule_version, false, 1, t.state, "
    "'sync', t.key FROM unnest(CAST(:keys AS bigint[]), CAST(:titles AS text[]), CAST(:rules AS text[]), CAST(:states AS text[])) AS t(key, title, rule, state) "
    'ON CONFLICT (project_id, calendar_event_key) WHERE calendar_event_key IS NOT NULL DO NOTHING '
    'RETURNING smart_album_key'
).bindparams(
    bindparam('keys', type_=_KEYS),
    bindparam('titles', type_=_TEXTS),
    bindparam('rules', type_=_TEXTS),
    bindparam('states', type_=_TEXTS),
)


async def insert_albums(
    session: AsyncSession, project: uuid.UUID, rule_version: int, rows: Sequence[NewAlbum]
) -> list[int]:
    """Store these albums (K1); an entry that already has one keeps it. Returns the keys of the albums
    made."""
    if not rows:
        return []
    found = await session.execute(
        INSERT_MANY,
        {
            'project': project,
            'rule_version': rule_version,
            'keys': [r.calendar_event_key for r in rows],
            'titles': [r.title for r in rows],
            'rules': [r.rule for r in rows],
            'states': [r.state for r in rows],
        },
    )
    return [int(k) for k in found.scalars()]


# upsert kept as written: a state machine: the revision and updated_at move only when the album was not saved yet
MAKE_SAVED = text(
    'INSERT INTO smart_albums (project_id, title, kind, rule, rule_version, pinned, revision, state, mode, '
    'calendar_event_key) '
    "VALUES (:project, :title, 'calendar_album', CAST(:rule AS jsonb), :rule_version, false, 1, 'saved', "
    ':mode, :key) '
    'ON CONFLICT (project_id, calendar_event_key) WHERE calendar_event_key IS NOT NULL DO UPDATE SET '
    "state = 'saved', "
    "mode = CASE WHEN smart_albums.state = 'saved' THEN smart_albums.mode ELSE EXCLUDED.mode END, "
    "revision = smart_albums.revision + CASE WHEN smart_albums.state = 'saved' THEN 0 ELSE 1 END, "
    "updated_at = CASE WHEN smart_albums.state = 'saved' THEN smart_albums.updated_at ELSE now() END "
    'RETURNING smart_album_key, smart_album_id'
)


async def make_saved(
    session: AsyncSession,
    project: uuid.UUID,
    rule_version: int,
    row: NewAlbum,
    mode: str,
) -> tuple[int, uuid.UUID]:
    """The saved album of an entry (K1): made, or the suggested or dismissed one brought to ``saved`` with
    ``mode``, or the saved one as it is. Returns its key and public id."""
    found = (
        await session.execute(
            MAKE_SAVED,
            {
                'project': project,
                'title': row.title,
                'rule': row.rule,
                'rule_version': rule_version,
                'mode': mode,
                'key': row.calendar_event_key,
            },
        )
    ).one()
    return int(found[0]), found[1]


async def album_ref(
    session: AsyncSession, project: uuid.UUID, album_id: uuid.UUID
) -> AlbumRef | None:
    """An album by its public id (``uq_smart_albums_smart_album_id``)."""
    row = (
        await session.execute(
            select(
                SmartAlbum.smart_album_key, SmartAlbum.kind, SmartAlbum.state, SmartAlbum.mode
            ).where(SmartAlbum.project_id == project, SmartAlbum.smart_album_id == album_id)
        )
    ).first()
    return None if row is None else AlbumRef(*row)


_SET_STATE = text(
    'UPDATE smart_albums SET state = :state, revision = revision + 1, updated_at = now() '
    "WHERE project_id = :project AND smart_album_key = :key AND kind = 'calendar_album' "
    'AND state = ANY(:allowed)'
).bindparams(bindparam('allowed', type_=_TEXTS))


async def set_state(
    session: AsyncSession, project: uuid.UUID, key: int, state: str, allowed: Sequence[str]
) -> bool:
    """Move a calendar album to ``state`` when it is in one of ``allowed``; whether it moved."""
    done = await session.execute(
        _SET_STATE, {'project': project, 'key': key, 'state': state, 'allowed': list(allowed)}
    )
    return bool(rows_affected(done))


_SET_MODE = text(
    'UPDATE smart_albums SET mode = :mode, revision = revision + 1, updated_at = now() '
    "WHERE project_id = :project AND smart_album_key = :key AND kind = 'calendar_album' AND mode <> :mode"
)


async def set_mode(session: AsyncSession, project: uuid.UUID, key: int, mode: str) -> None:
    """Set a calendar album's mode (a no-op when it already has it)."""
    await session.execute(_SET_MODE, {'project': project, 'key': key, 'mode': mode})


async def add_only_albums(
    session: AsyncSession, project: uuid.UUID, entry_keys: Sequence[int]
) -> list[tuple[int, uuid.UUID]]:
    """The saved ``add_only`` albums of these entries: key and public id (``uq_smart_albums_calendar_event``)."""
    if not entry_keys:
        return []
    rows = await session.execute(
        select(SmartAlbum.smart_album_key, SmartAlbum.smart_album_id).where(
            SmartAlbum.project_id == project,
            SmartAlbum.calendar_event_key.in_(list(entry_keys)),
            SmartAlbum.state == 'saved',
            SmartAlbum.mode == 'add_only',
        )
    )
    return [(int(k), i) for k, i in rows]


async def pin_photos(
    session: AsyncSession,
    project: uuid.UUID,
    album_key: int,
    where: Sequence[str],
    params: Mapping[str, Any],
) -> int:
    """A ``pinned`` override of ``album_key`` for every photo ``where`` keeps now (the album's own test),
    one statement; a photo that already has an override keeps it (a photo taken out stays out, a photo the
    person added stays theirs). A pin is a machine decision: it is not an add and stays under the utility test.
    Returns the overrides written."""
    sql = (
        'INSERT INTO smart_album_overrides (smart_album_key, photo_key, project_id, decision) '  # nosec B608  constant fragments; values are bound
        f"SELECT :pin_album, s.photo_key, :pin_project, 'pinned' FROM photo_state s WHERE {' AND '.join(where)} "
        'ON CONFLICT (smart_album_key, photo_key) DO NOTHING RETURNING 1'
    )
    found = await session.execute(
        text(sql), {**params, 'pin_album': album_key, 'pin_project': project}
    )
    return len(found.all())


# upsert kept as written: created_at moves with a changed decision and the statement is guarded on that one column
_OVERRIDE = text(
    'INSERT INTO smart_album_overrides (smart_album_key, photo_key, project_id, decision) '
    'SELECT :album, k, :project, :decision FROM unnest(CAST(:keys AS bigint[])) AS t(k) '
    'ON CONFLICT (smart_album_key, photo_key) DO UPDATE SET decision = EXCLUDED.decision, created_at = now() '
    'WHERE smart_album_overrides.decision <> EXCLUDED.decision RETURNING 1'
).bindparams(bindparam('keys', type_=_KEYS))


async def set_overrides(
    session: AsyncSession,
    project: uuid.UUID,
    album_key: int,
    photo_keys: Sequence[int],
    decision: str,
) -> int:
    """Record ``decision`` (``added`` or ``removed``) for these photos of an album in one upsert (K3);
    a photo that held the opposite decision flips. Returns how many rows changed."""
    if not photo_keys:
        return 0
    found = await session.execute(
        _OVERRIDE,
        {'album': album_key, 'project': project, 'decision': decision, 'keys': list(photo_keys)},
    )
    return len(found.all())


_OVERRIDES_OF = text(
    'SELECT photo_key, decision FROM smart_album_overrides '
    'WHERE smart_album_key = :album AND photo_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=_KEYS))
_RESTORE_ADDED = text(
    "UPDATE smart_album_overrides SET decision = 'added', created_at = now() "
    "WHERE smart_album_key = :album AND photo_key = ANY(:keys) AND decision = 'removed' RETURNING 1"
).bindparams(bindparam('keys', type_=_KEYS))
_CLEAR_REMOVED = text(
    'DELETE FROM smart_album_overrides '
    "WHERE smart_album_key = :album AND photo_key = ANY(:keys) AND decision = 'removed' RETURNING 1"
).bindparams(bindparam('keys', type_=_KEYS))


async def overrides_of(
    session: AsyncSession, album_key: int, photo_keys: Sequence[int]
) -> dict[int, str]:
    """The decision (``added`` or ``removed``) the person recorded for each of these photos of an album, in one
    read of the primary key's leading column; a photo with none is left out."""
    if not photo_keys:
        return {}
    found = await session.execute(_OVERRIDES_OF, {'album': album_key, 'keys': list(photo_keys)})
    return {int(k): d for k, d in found}


async def restore_overrides(
    session: AsyncSession, album_key: int, *, added: Sequence[int], cleared: Sequence[int]
) -> int:
    """Put the overrides of a take-out back: the ``added`` photos that are still taken out are added again and
    the ``cleared`` ones, that had no override, lose theirs. A photo the person decided on again since is left
    as they decided. Returns the overrides changed."""
    changed = 0
    for statement, keys in ((_RESTORE_ADDED, added), (_CLEAR_REMOVED, cleared)):
        if keys:
            found = await session.execute(statement, {'album': album_key, 'keys': list(keys)})
            changed += len(found.all())
    return changed


def candidate_marks_sql(*, meanings_on: bool) -> str:
    """The utility test and the person's take-out of each photo of ``:keys`` for the album ``:album``, in one
    statement: the photo state by its primary key and the override by its primary key."""
    kept = ' AND '.join(utility_clause(meanings_on))
    return (
        f'SELECT s.photo_key, NOT ({kept}) AS utility, '  # nosec B608  constant fragments; values are bound
        "COALESCE(o.decision = 'removed', false) AS taken_out "
        'FROM photo_state s LEFT JOIN smart_album_overrides o '
        'ON o.smart_album_key = :album AND o.photo_key = s.photo_key '
        'WHERE s.project_id = :project AND s.photo_key = ANY(:keys)'
    )


async def candidate_marks(
    session: AsyncSession,
    project: uuid.UUID,
    album_key: int,
    photo_keys: Sequence[int],
    *,
    meanings_on: bool,
) -> dict[int, tuple[bool, bool]]:
    """For each photo ``(is a utility photo, was taken out by the person)``."""
    if not photo_keys:
        return {}
    statement = text(candidate_marks_sql(meanings_on=meanings_on)).bindparams(
        bindparam('keys', type_=_KEYS)
    )
    found = await session.execute(
        statement, {'album': album_key, 'project': project, 'keys': list(photo_keys)}
    )
    return {int(k): (bool(u), bool(t)) for k, u, t in found}


async def override_counts(
    session: AsyncSession, album_keys: Sequence[int]
) -> dict[int, tuple[int, int]]:
    """For each album the photos the person added and the photos taken out by hand (a pin is neither), in one
    grouped read of the primary key's leading column."""
    if not album_keys:
        return {}
    rows = await session.execute(
        select(SmartAlbumOverride.smart_album_key, SmartAlbumOverride.decision, func.count())
        .where(SmartAlbumOverride.smart_album_key.in_(list(album_keys)))
        .group_by(SmartAlbumOverride.smart_album_key, SmartAlbumOverride.decision)
    )
    out: dict[int, tuple[int, int]] = {}
    for key, decision, n in rows:
        added, removed = out.get(int(key), (0, 0))
        if decision == 'added':
            added += n
        elif decision == 'removed':
            removed += n
        out[int(key)] = (added, removed)
    return out


@dataclass(frozen=True)
class AlbumOfEntry:
    """A calendar album with the entry it follows: its state, whether the entry is private now, and the
    fields of the entry's window."""

    smart_album_key: int
    state: str
    private: bool
    entry: EntryTimes


async def albums_of_entries(
    session: AsyncSession, project: uuid.UUID, where: ColumnElement[bool]
) -> list[AlbumOfEntry]:
    """The calendar albums of the entries ``where`` names (a condition on ``calendar_events``), each with its
    entry's window fields: one statement over ``uq_smart_albums_calendar_event``."""
    rows = await session.execute(
        select(
            SmartAlbum.smart_album_key,
            SmartAlbum.state,
            CalendarEvent.visibility,
            CalendarEvent.calendar_event_id,
            CalendarEvent.start_at,
            CalendarEvent.end_at,
            CalendarEvent.start_date,
            CalendarEvent.end_date,
            CalendarEvent.time_zone,
        )
        .join(CalendarEvent, CalendarEvent.calendar_event_key == SmartAlbum.calendar_event_key)
        .where(SmartAlbum.project_id == project, where)
    )
    return [
        AlbumOfEntry(int(r[0]), r[1], r[2] in PRIVATE_VISIBILITIES, EntryTimes(*r[3:]))
        for r in rows
    ]


FREEZE_RULES = text(
    'UPDATE smart_albums a SET rule = CAST(t.rule AS jsonb), '
    'title = CASE WHEN t.private THEN :private_title ELSE a.title END, '
    'revision = a.revision + 1, updated_at = now() '
    'FROM unnest(CAST(:keys AS bigint[]), CAST(:rules AS text[]), CAST(:privates AS boolean[])) '
    'AS t(key, rule, private) '
    'WHERE a.project_id = :project AND a.smart_album_key = t.key'
).bindparams(
    bindparam('keys', type_=_KEYS),
    bindparam('rules', type_=_TEXTS),
    bindparam('privates', type_=ARRAY(Boolean())),
)


async def freeze_rules(
    session: AsyncSession, project: uuid.UUID, rules: Mapping[int, tuple[str, bool]]
) -> None:
    """Replace the rule of each album (by key) with its JSON text, in one statement; an album whose entry is
    private (the flag) takes the private title, so the entry's words are not kept once the entry is gone."""
    if rules:
        await session.execute(
            FREEZE_RULES,
            {
                'project': project,
                'private_title': PRIVATE_SUMMARY,
                'keys': list(rules),
                'rules': [rule for rule, _ in rules.values()],
                'privates': [private for _, private in rules.values()],
            },
        )


async def delete_albums(session: AsyncSession, project: uuid.UUID, keys: Sequence[int]) -> None:
    """Delete these albums (their overrides go with them by the foreign key)."""
    if keys:
        await session.execute(
            delete(SmartAlbum).where(
                SmartAlbum.project_id == project, SmartAlbum.smart_album_key.in_(list(keys))
            )
        )


_DROP_HIDDEN = text(
    'DELETE FROM smart_albums a USING calendar_events e '
    "WHERE a.project_id = :project AND a.state <> 'saved' AND e.calendar_event_key = a.calendar_event_key "
    'AND e.project_id = :project AND e.source_key = :source AND e.external_id = ANY(:ids) '
    "AND (e.status = 'cancelled' OR e.visibility = ANY(:private))"
).bindparams(bindparam('ids', type_=_TEXTS), bindparam('private', type_=_TEXTS))


async def drop_hidden_albums(
    session: AsyncSession, project: uuid.UUID, source_key: int, external_ids: Sequence[str]
) -> None:
    """Delete the suggested and dismissed albums of those entries of a calendar (``external_ids``) that are now
    private or cancelled, so such an entry never shows its title; a saved album stays, the person kept it. Runs
    under the album lock, so a suggestion made meanwhile is deleted too; the entries by
    ``uq_calendar_events_source_external``, their albums by ``uq_smart_albums_calendar_event``."""
    if not external_ids:
        return
    await lock(session, project)
    await session.execute(
        _DROP_HIDDEN,
        {
            'project': project,
            'source': source_key,
            'ids': list(external_ids),
            'private': sorted(PRIVATE_VISIBILITIES),
        },
    )
