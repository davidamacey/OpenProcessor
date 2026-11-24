"""Reads of the stored matches of meanings (INTERFACE section 12, statements R1 to R8).

A meaning is an entity of kind ``meaning`` with one ``meaning_details`` row; a photo match is a
``membership_state`` row (subject kind ``photo``, ``weight`` the score). Every function takes a session
inside ``project_tx`` and keys in batches, never one photo at a time, and never commits. Every read of
meanings filters ``meaning_details.active``: a meaning the document no longer holds matches nothing.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import ARRAY, BigInteger, String, bindparam, text


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

TOP_LIMIT: Final = 200
"""The most photos :func:`top_photos_of_meaning` returns."""
COUNT_CAP: Final = 10_000
"""A count under a rule stops here: the answer says "more than" (``count_capped``)."""

_KEYS = ARRAY(BigInteger())

# R5 for a batch: which of the photos are members of an active utility meaning (the subject index)
_UTILITY_OF = text(
    """WITH held AS MATERIALIZED (
  SELECT entity_key, subject_key FROM membership_state
  WHERE project_id = :project AND subject_kind = 'photo' AND subject_key = ANY(:keys)
)
SELECT DISTINCT h.subject_key FROM held h
JOIN meaning_details d ON d.entity_key = h.entity_key
WHERE d.meaning_kind = 'utility' AND d.active"""
).bindparams(bindparam('keys', type_=_KEYS))

# R8: each active utility meaning reads at most :lim members after the cursor from the primary key of
# membership_state (already in photo-key order); the few lists are merged and cut again
_UTILITY_PAGE = text(
    """SELECT subject_key FROM (
  SELECT m.subject_key
  FROM meaning_details d
  CROSS JOIN LATERAL (
    SELECT subject_key FROM membership_state
    WHERE entity_key = d.entity_key AND subject_kind = 'photo' AND subject_key > :after
    ORDER BY subject_key LIMIT :lim
  ) m
  WHERE d.project_id = :project AND d.meaning_kind = 'utility' AND d.active
) u GROUP BY subject_key ORDER BY subject_key LIMIT :lim"""
)


# R1: the meanings page, most photos first (ix_entity_state_list), after the cursor's (count, key)
_PAGE_BASE = (
    'SELECT es.entity_key, e.entity_id, es.name, d.meaning_kind, es.member_count FROM entity_state es '
    'JOIN entities e ON e.entity_key = es.entity_key '
    'JOIN meaning_details d ON d.entity_key = es.entity_key '
    "WHERE es.project_id = :project AND es.kind = 'meaning' AND es.state = 'active' "
    'AND NOT es.hidden AND es.merged_into IS NULL AND es.member_count > 0 AND d.active '
    'AND d.meaning_kind = ANY(:kinds)'
)
_PAGE_AFTER = (
    ' AND (es.member_count < :count OR (es.member_count = :count AND es.entity_key > :key))'
)
_PAGE_ORDER = ' ORDER BY es.member_count DESC, es.entity_key LIMIT :limit'
_STRINGS = ARRAY(String())

# one active meaning by its wire id (uq_entities_entity_id)
_ONE = text(
    'SELECT es.entity_key, e.entity_id, es.name, d.meaning_kind, es.member_count FROM entities e '
    'JOIN entity_state es ON es.entity_key = e.entity_key '
    'JOIN meaning_details d ON d.entity_key = e.entity_key '
    "WHERE e.project_id = :project AND e.entity_id = :id AND es.kind = 'meaning' "
    "AND es.state = 'active' AND NOT es.hidden AND es.merged_into IS NULL AND d.active"
)
_KEY_OF = text(
    'SELECT es.entity_key FROM entities e JOIN entity_state es ON es.entity_key = e.entity_key '
    'JOIN meaning_details d ON d.entity_key = e.entity_key '
    "WHERE e.project_id = :project AND e.entity_id = :id AND es.kind = 'meaning' "
    "AND es.state = 'active' AND NOT es.hidden AND es.merged_into IS NULL AND d.active"
)
# an active meaning by its name (at most 300 per project, read from ix_entity_state_list)
_BY_NAME = text(
    'SELECT es.entity_key FROM entity_state es JOIN meaning_details d ON d.entity_key = es.entity_key '
    "WHERE es.project_id = :project AND es.kind = 'meaning' AND es.name = :name "
    "AND es.state = 'active' AND d.active"
)

# R4 for a batch of photos: the memberships by the subject index first, then the meaning rows by key
_OF_PHOTOS = text(
    """WITH held AS MATERIALIZED (
  SELECT entity_key, subject_key, weight FROM membership_state
  WHERE project_id = :project AND subject_kind = 'photo' AND subject_key = ANY(:keys)
)
SELECT h.subject_key, h.entity_key, e.entity_id, es.name, d.meaning_kind, h.weight
FROM held h
JOIN meaning_details d ON d.entity_key = h.entity_key
JOIN entity_state es ON es.entity_key = h.entity_key
JOIN entities e ON e.entity_key = h.entity_key
WHERE d.active AND es.state = 'active' AND d.meaning_kind = ANY(:kinds)
ORDER BY h.subject_key, h.weight DESC NULLS LAST, h.entity_key"""
).bindparams(bindparam('keys', type_=_KEYS), bindparam('kinds', type_=_STRINGS))

# R6 for a batch of events (the primary key of event_meanings)
_OF_EVENTS = text(
    """SELECT em.entity_key AS event_key, em.meaning_entity_key AS entity_key, e.entity_id, es.name,
       d.meaning_kind, em.score, em.share
FROM event_meanings em
JOIN meaning_details d ON d.entity_key = em.meaning_entity_key
JOIN entity_state es ON es.entity_key = em.meaning_entity_key
JOIN entities e ON e.entity_key = em.meaning_entity_key
WHERE em.entity_key = ANY(:keys) AND d.active AND es.state = 'active'
ORDER BY em.entity_key, em.score DESC, em.meaning_entity_key"""
).bindparams(bindparam('keys', type_=_KEYS))

_MEMBERS = text(
    """SELECT subject_key FROM membership_state
WHERE entity_key = :meaning AND subject_kind = 'photo' AND subject_key = ANY(:keys)"""
).bindparams(bindparam('keys', type_=_KEYS))
_LANGUAGE = text("SELECT library ->> 'language' FROM project_settings WHERE project_id = :project")
_LAST_WRITE = text('SELECT max(updated_at) FROM meaning_details WHERE project_id = :project')


@dataclass(frozen=True)
class MeaningRow:
    """One meaning entity as the routes serve it (the wire id, never the key, leaves the service)."""

    entity_key: int
    entity_id: str
    name: str
    meaning_kind: str
    member_count: int


@dataclass(frozen=True)
class PhotoMeaningRow:
    """A meaning a photo is a stored match of, with the score the build stored (``None``: a person
    added it)."""

    photo_key: int
    entity_key: int
    entity_id: str
    name: str
    meaning_kind: str
    weight: float | None


@dataclass(frozen=True)
class EventMeaningRow:
    event_key: int
    entity_key: int
    entity_id: str
    name: str
    meaning_kind: str
    score: float
    share: float | None


@dataclass(frozen=True)
class KeyPage:
    """Photo keys in ascending order and the cursor of the next page (``None``: the end)."""

    photo_keys: list[int]
    next_cursor: int | None


async def utility_photo_keys(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> set[int]:
    """The photos among ``photo_keys`` that are stored matches of an active utility meaning."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return set()
    found = await session.execute(_UTILITY_OF, {'project': project, 'keys': wanted})
    return {int(r.subject_key) for r in found}


async def utility_photo_page(
    session: AsyncSession, project: uuid.UUID, cursor: int | None, limit: int
) -> KeyPage:
    """A page of the photos that match an active utility meaning, by photo key; ``cursor`` is the last
    key of the page before (``None``: the first page)."""
    rows = await session.execute(
        _UTILITY_PAGE, {'project': project, 'after': cursor or 0, 'lim': limit + 1}
    )
    keys = [int(r.subject_key) for r in rows]
    page = keys[:limit]
    return KeyPage(page, page[-1] if len(keys) > limit else None)


def _meaning(r: Any) -> MeaningRow:
    return MeaningRow(r.entity_key, str(r.entity_id), r.name, r.meaning_kind, r.member_count)


async def list_meanings_page(
    session: AsyncSession,
    project: uuid.UUID,
    kinds: Sequence[str],
    after: tuple[int, int] | None,
    limit: int,
) -> list[MeaningRow]:
    """R1: the active meanings of the kinds that hold photos, most photos first, after the cursor's
    ``(member count, key)``; at most ``limit`` rows (the caller asks one more to know whether a page
    follows)."""
    params: dict[str, Any] = {'project': project, 'kinds': list(kinds), 'limit': limit}
    more = ''
    if after is not None:
        params |= {'count': after[0], 'key': after[1]}
        more = _PAGE_AFTER
    statement = text(_PAGE_BASE + more + _PAGE_ORDER).bindparams(bindparam('kinds', type_=_STRINGS))
    return [_meaning(r) for r in await session.execute(statement, params)]


async def meaning_key(session: AsyncSession, project: uuid.UUID, meaning_id: str) -> int | None:
    """The key of the active meaning with this wire id (what a list of its photos is built on);
    ``None`` for another entity, a deactivated meaning or an unknown id. Raises ``ValueError`` for an
    id that is not a uuid."""
    found = await session.execute(_KEY_OF, {'project': project, 'id': uuid.UUID(meaning_id)})
    return found.scalar_one_or_none()


async def meaning_row(
    session: AsyncSession, project: uuid.UUID, meaning_id: str
) -> MeaningRow | None:
    """The active meaning with this wire id; ``None`` for another entity, a deactivated meaning or an
    unknown id. Raises ``ValueError`` for an id that is not a uuid."""
    found = (
        await session.execute(_ONE, {'project': project, 'id': uuid.UUID(meaning_id)})
    ).one_or_none()
    return None if found is None else _meaning(found)


async def meaning_key_named(session: AsyncSession, project: uuid.UUID, name: str) -> int | None:
    """The key of the active meaning called ``name``."""
    found = (await session.execute(_BY_NAME, {'project': project, 'name': name})).first()
    return None if found is None else int(found.entity_key)


async def counts_under_rules(
    session: AsyncSession,
    project: uuid.UUID,
    meaning_keys: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
) -> dict[int, int]:
    """R2: the photos of each meaning that the list conjuncts ``where`` (over ``photo_state s``, with
    their bound ``params``) keep, one ``LATERAL`` count per key stopped at :data:`COUNT_CAP` + 1, so a
    value above the cap means "more than"."""
    wanted = sorted(set(meaning_keys))
    if not wanted:
        return {}
    conjuncts = ''.join(f' AND {c}' for c in where)
    statement = text(
        'SELECT k.entity_key, c.n FROM unnest(CAST(:meaning_keys AS bigint[])) AS k(entity_key) '  # nosec B608  constant fragments; values are bound
        'CROSS JOIN LATERAL (SELECT count(*) AS n FROM (SELECT 1 FROM membership_state m '
        'JOIN photo_state s ON s.photo_key = m.subject_key '
        "WHERE m.entity_key = k.entity_key AND m.subject_kind = 'photo' "
        f'AND s.project_id = :project{conjuncts} LIMIT :cap_plus) capped) c'
    )
    found = await session.execute(
        statement,
        {**params, 'project': project, 'meaning_keys': wanted, 'cap_plus': COUNT_CAP + 1},
    )
    return {int(r.entity_key): int(r.n) for r in found}


async def meanings_of_photos(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int], kinds: Sequence[str]
) -> dict[int, list[PhotoMeaningRow]]:
    """R4: the active meanings each photo is a stored match of, best score first (a person-added
    match, which has no score, last), restricted to ``kinds``."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return {}
    found = await session.execute(
        _OF_PHOTOS, {'project': project, 'keys': wanted, 'kinds': list(kinds)}
    )
    result: dict[int, list[PhotoMeaningRow]] = {}
    for r in found:
        result.setdefault(int(r.subject_key), []).append(
            PhotoMeaningRow(
                int(r.subject_key),
                r.entity_key,
                str(r.entity_id),
                r.name,
                r.meaning_kind,
                None if r.weight is None else float(r.weight),
            )
        )
    return result


async def meanings_of_events(
    session: AsyncSession, event_keys: Sequence[int]
) -> dict[int, list[EventMeaningRow]]:
    """R6: the active meanings each event matches, best score first."""
    wanted = sorted(set(event_keys))
    if not wanted:
        return {}
    result: dict[int, list[EventMeaningRow]] = {}
    for r in await session.execute(_OF_EVENTS, {'keys': wanted}):
        result.setdefault(int(r.event_key), []).append(
            EventMeaningRow(
                int(r.event_key),
                r.entity_key,
                str(r.entity_id),
                r.name,
                r.meaning_kind,
                float(r.score),
                None if r.share is None else float(r.share),
            )
        )
    return result


async def top_photos_of_meaning(
    session: AsyncSession,
    project: uuid.UUID,
    meaning_key: int,
    limit: int,
    *,
    where: Sequence[str] = (),
    params: Mapping[str, Any] | None = None,
) -> list[int]:
    """R7: the best-scoring stored matches of one meaning, best first (``ix_membership_state_weight``),
    at most ``min(limit, TOP_LIMIT)``, kept inside the list conjuncts ``where`` (the filter and the view
    clauses over ``photo_state s``, with their bound ``params``), so a hidden photo never comes back."""
    conjuncts = ''.join(f' AND {c}' for c in where)
    statement = text(
        'SELECT m.subject_key FROM membership_state m JOIN photo_state s '  # nosec B608  constant fragments; values are bound
        'ON s.photo_key = m.subject_key '
        "WHERE m.entity_key = :meaning AND m.subject_kind = 'photo' "
        f'AND s.project_id = :project{conjuncts} ORDER BY m.weight DESC, m.subject_key LIMIT :lim'
    )
    found = await session.execute(
        statement,
        {
            **(params or {}),
            'meaning': meaning_key,
            'project': project,
            'lim': min(limit, TOP_LIMIT),
        },
    )
    return [int(r.subject_key) for r in found]


async def members_among(
    session: AsyncSession, meaning_key: int, photo_keys: Sequence[int]
) -> set[int]:
    """The photos among ``photo_keys`` that are stored matches of the meaning (its primary key)."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return set()
    found = await session.execute(_MEMBERS, {'meaning': meaning_key, 'keys': wanted})
    return {int(r.subject_key) for r in found}


async def library_language(session: AsyncSession, project: uuid.UUID) -> str | None:
    """The library's ``language`` setting (``project_settings.library``), ``None`` when unset."""
    return (await session.execute(_LANGUAGE, {'project': project})).scalar_one_or_none()


async def last_meaning_write(session: AsyncSession, project: uuid.UUID) -> dt.datetime | None:
    """When a meaning's row was last written: the build moves ``meaning_details.updated_at``."""
    return (await session.execute(_LAST_WRITE, {'project': project})).scalar_one_or_none()


__all__ = [
    'COUNT_CAP',
    'TOP_LIMIT',
    'EventMeaningRow',
    'KeyPage',
    'MeaningRow',
    'PhotoMeaningRow',
    'counts_under_rules',
    'last_meaning_write',
    'library_language',
    'list_meanings_page',
    'meaning_key',
    'meaning_key_named',
    'meaning_row',
    'meanings_of_events',
    'meanings_of_photos',
    'members_among',
    'top_photos_of_meaning',
    'utility_photo_keys',
    'utility_photo_page',
]
