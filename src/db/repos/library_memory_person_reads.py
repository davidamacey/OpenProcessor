"""Reads of the memories engine that start from a person: the important people, a person's eligible
photos, and how many events a set of photos spans. Every function takes a session already inside
``project_tx`` and the eligibility conjuncts of
:mod:`src.services.library.memories.eligibility`.

Statements and the index each uses: ``important_people`` the ``entity_state`` kind index (a person's
row by ``member_count``) and, per person, the ``present_at`` rows of the knowledge graph by
``ix_entity_relations_src``; ``person_photos`` ``ix_face_state_person_entity_key`` (the person's faces), the
primary keys of ``faces`` and ``photo_state``; ``person_photos_at`` the event's members by the primary key of ``membership_state`` and the person's face in each by
``ix_faces_photo_key``; ``group_photos`` the group's ``gathered_at`` rows by the primary key of ``entity_relations``, the
members of those events and their faces by ``ix_faces_photo_key``; ``events_spanned`` ``ix_membership_state_subject`` (the
photos' memberships) then the primary key of ``entities``; ``people_of_events`` the members of the
events by ``entity_key`` (the primary key of ``membership_state``), the faces of those photos (one pass over
``faces`` when the events are most of the library, as the standout rule asks it; ``ix_faces_photo_key`` for a
few) and the primary keys of ``face_state`` and ``entity_state``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.domain.graph_people import is_important


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

OWNING = ('assigned', 'confirmed')


@dataclass(frozen=True)
class ImportantPerson:
    person_key: int
    name: str | None
    photo_count: int


async def important_people(
    session: AsyncSession, project: uuid.UUID, min_photos: int, min_days: int
) -> list[ImportantPerson]:
    """The live, visible people with at least ``min_photos`` photos that the one importance rule
    (:func:`~src.domain.graph_people.is_important`) keeps: named, or present on ``min_days`` distinct local days
    (the ``present_at`` rows of the graph; none before its first build), most photos first. ``name`` is ``None``
    for an unnamed one."""
    rows = await session.execute(
        text(
            'SELECT es.entity_key AS person_key, es.name, es.member_count AS photo_count, '
            'COALESCE(d.n_days, 0) AS n_days FROM entity_state es '
            'LEFT JOIN LATERAL (SELECT count(DISTINCT r.first_at::date) AS n_days '
            'FROM entity_relations r WHERE r.project_id = :project '
            "AND r.relation = 'present_at' AND r.src_key = es.entity_key) d ON true "
            "WHERE es.project_id = :project AND es.kind = 'person' "
            'AND es.merged_into IS NULL AND NOT es.hidden '
            'AND es.member_count >= :min ORDER BY es.member_count DESC, es.entity_key'
        ),
        {'project': project, 'min': min_photos},
    )
    return [
        ImportantPerson(r.person_key, r.name, r.photo_count)
        for r in rows
        if is_important(named=r.name is not None, n_days=r.n_days, min_days=min_days)
    ]


async def person_photos(
    session: AsyncSession,
    project: uuid.UUID,
    person_key: int,
    where: Sequence[str],
    params: Mapping[str, Any],
    limit: int,
) -> list[int]:
    """The eligible photos holding a face that is the person's, oldest first, at most ``limit``."""
    tests = ''.join(f' AND {w}' for w in where)
    sql = (
        'SELECT s.photo_key FROM photo_state s WHERE s.project_id = :project '  # nosec B608  constant fragments; values are bound
        'AND s.photo_key IN (SELECT f.photo_key FROM face_state fs JOIN faces f ON f.face_key = fs.face_key '
        f'WHERE fs.person_entity_key = :person AND fs.person_state = ANY(:owning)){tests} '
        'ORDER BY s.taken_local, s.photo_key LIMIT :limit'
    )
    rows = await session.execute(
        text(sql),
        {
            **params,
            'project': project,
            'person': person_key,
            'owning': list(OWNING),
            'limit': limit,
        },
    )
    return [int(k) for k in rows.scalars()]


async def person_photos_at(
    session: AsyncSession,
    project: uuid.UUID,
    person_key: int,
    event_key: int,
    where: Sequence[str],
    params: Mapping[str, Any],
    limit: int,
) -> list[int]:
    """The eligible photos of the event that hold a face that is the person's, oldest first, at most ``limit``."""
    tests = ''.join(f' AND {w}' for w in where)
    sql = (
        'SELECT s.photo_key FROM photo_state s WHERE s.project_id = :project '  # nosec B608  constant fragments; values are bound
        'AND s.photo_key IN (SELECT m.subject_key FROM membership_state m WHERE m.entity_key = :event '
        "AND m.project_id = :project AND m.subject_kind = 'photo') "
        'AND EXISTS (SELECT 1 FROM faces f JOIN face_state fs ON fs.face_key = f.face_key '
        'WHERE f.photo_key = s.photo_key AND f.project_id = :project AND fs.person_entity_key = :person '
        f'AND fs.person_state = ANY(:owning)){tests} '
        'ORDER BY s.taken_local, s.photo_key LIMIT :limit'
    )
    rows = await session.execute(
        text(sql),
        {
            **params,
            'project': project,
            'person': person_key,
            'event': event_key,
            'owning': list(OWNING),
            'limit': limit,
        },
    )
    return [int(k) for k in rows.scalars()]


async def group_photos(
    session: AsyncSession,
    project: uuid.UUID,
    group_key: int,
    members: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
    limit: int,
) -> list[int]:
    """The eligible photos of the group's gatherings that show at least two of its ``members``, oldest first, at most
    ``limit``."""
    tests = ''.join(f' AND {w}' for w in where)
    sql = (
        'SELECT s.photo_key FROM photo_state s WHERE s.project_id = :project '  # nosec B608  constant fragments; values are bound
        'AND s.photo_key IN (SELECT f.photo_key FROM entity_relations g '
        "JOIN membership_state m ON m.entity_key = g.dst_key AND m.project_id = :project AND m.subject_kind = 'photo' "
        'JOIN faces f ON f.photo_key = m.subject_key AND f.project_id = :project '
        'JOIN face_state fs ON fs.face_key = f.face_key AND fs.person_state = ANY(:owning) '
        "WHERE g.project_id = :project AND g.relation = 'gathered_at' AND g.src_key = :group "
        'AND fs.person_entity_key = ANY(CAST(:members AS bigint[])) '
        f'GROUP BY f.photo_key HAVING count(DISTINCT fs.person_entity_key) >= 2){tests} '
        'ORDER BY s.taken_local, s.photo_key LIMIT :limit'
    )
    rows = await session.execute(
        text(sql),
        {
            **params,
            'project': project,
            'group': group_key,
            'members': sorted(set(members)),
            'owning': list(OWNING),
            'limit': limit,
        },
    )
    return [int(k) for k in rows.scalars()]


async def events_spanned(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> int:
    """How many distinct events (not trips) the photos belong to."""
    if not photo_keys:
        return 0
    value = (
        await session.execute(
            text(
                'SELECT count(DISTINCT m.entity_key) FROM membership_state m '
                'JOIN entities e ON e.entity_key = m.entity_key '
                "WHERE m.project_id = :project AND m.subject_kind = 'photo' "
                "AND m.subject_key = ANY(CAST(:keys AS bigint[])) AND e.kind = 'event'"
            ),
            {'project': project, 'keys': sorted(set(photo_keys))},
        )
    ).scalar_one()
    return int(value)


@dataclass(frozen=True)
class EventPeople:
    """The people of one event: person clusters seen in enough photos, and how many of those are named."""

    people: int
    named: int


async def people_of_events(
    session: AsyncSession, project: uuid.UUID, event_keys: Sequence[int], min_photos: int
) -> dict[int, EventPeople]:
    """The person clusters (live, visible, ``assigned`` or ``confirmed`` faces) seen in at least
    ``min_photos`` photos of each event or trip, and how many of them are named, in one grouped statement
    (an event with none is absent)."""
    if not event_keys:
        return {}
    rows = await session.execute(
        text(
            'SELECT t.entity_key, count(*) AS people, count(*) FILTER (WHERE t.named) AS named FROM ('
            'SELECT m.entity_key, fs.person_entity_key, bool_or(es.name IS NOT NULL) AS named '
            'FROM membership_state m '
            'JOIN faces f ON f.photo_key = m.subject_key AND f.project_id = :project '
            'JOIN face_state fs ON fs.face_key = f.face_key AND fs.person_state = ANY(:owning) '
            'JOIN entity_state es ON es.entity_key = fs.person_entity_key '
            'WHERE m.entity_key = ANY(CAST(:events AS bigint[])) '
            "AND m.subject_kind = 'photo' AND m.project_id = :project "
            'AND es.merged_into IS NULL AND NOT es.hidden '
            'GROUP BY m.entity_key, fs.person_entity_key '
            'HAVING count(DISTINCT m.subject_key) >= :min_photos) t GROUP BY t.entity_key'
        ),
        {
            'project': project,
            'events': sorted(set(event_keys)),
            'owning': list(OWNING),
            'min_photos': min_photos,
        },
    )
    return {int(r.entity_key): EventPeople(int(r.people), int(r.named)) for r in rows}
