"""The SQL of shared people: a recipient's links from their own persons to persons of a library shared with them.

Every function takes a session inside ``project_tx`` of the library whose rows it reads and never commits.
Only the recipient's library has ``person_links`` rows (chapter 15 finding B8), so no statement here joins a
row of one library to a row of another: the owner's side and the recipient's side are read in two
transactions and meet in Python, on the owner's person wire id. S17 is the pair of indexes of
``person_links`` (``ix_person_links_person``, ``ix_person_links_other``).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, Text, bindparam, text
from sqlalchemy.dialects.postgresql import UUID

from src.db.repos.person_faces import OWNING


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())


@dataclass(frozen=True)
class LinkRow:
    """A link of one of the library's persons to a person of another library."""

    link_key: int
    link_id: uuid.UUID
    other_project_id: uuid.UUID
    other_person_entity_id: uuid.UUID
    state: str
    created_at: dt.datetime
    decided_at: dt.datetime | None


# The persons among some keys that no one chose to keep out of sharing (the entities unique key
# uq_entities_entity_id leads with the project; pk_person_share_optouts for the opt-out).
_SHAREABLE = text(
    """SELECT e.entity_key, e.entity_id FROM entities e
WHERE e.project_id = :p AND e.kind = 'person' AND e.entity_key = ANY(:keys)
  AND NOT EXISTS (SELECT 1 FROM person_share_optouts o
                  WHERE o.project_id = e.project_id AND o.person_entity_key = e.entity_key)"""
).bindparams(bindparam('keys', type_=_KEYS))

# The recipient's own name for each person of the other library that one of their persons is accepted
# as (ix_person_links_other on the other library and person; the name by the entity_state primary key).
# A person linked twice answers the oldest link, so the answer never flips.
NAMES_OF_LINKED = text(
    """SELECT DISTINCT ON (l.other_person_entity_id) l.other_person_entity_id, s.name
FROM person_links l JOIN entity_state s ON s.entity_key = l.person_entity_key
WHERE l.project_id = :p AND l.other_project_id = :other AND l.state = 'accepted'
  AND l.other_person_entity_id = ANY(:ids) AND s.name IS NOT NULL
ORDER BY l.other_person_entity_id, l.link_key"""
).bindparams(bindparam('ids', type_=ARRAY(UUID(as_uuid=True))))


MAX_REGROUPS = 64
"""How many regroups back (or on) a person is followed: a bound on the recursion, not a rule."""
# The persons whose faces a regroup gave to some persons, and so on back (ix_entities_successor_key, one probe per
# person found), the nearest first.
EARLIER_PERSONS = text(
    """WITH RECURSIVE earlier AS (
  SELECT e.entity_key, e.entity_id, e.successor_key AS person, 1 AS depth FROM entities e
  WHERE e.project_id = :p AND e.successor_key = ANY(:keys)
  UNION ALL
  SELECT e.entity_key, e.entity_id, b.person, b.depth + 1 FROM earlier b
  JOIN entities e ON e.successor_key = b.entity_key AND e.project_id = :p WHERE b.depth < :max_depth)
SELECT entity_key, entity_id, person FROM earlier ORDER BY person, depth, entity_key"""
).bindparams(bindparam('keys', type_=_KEYS))
# The person that holds the faces of a person now (the primary key of entities, one probe per regroup).
PERSON_NOW = text(
    """WITH RECURSIVE later AS (
  SELECT e.entity_key, e.successor_key, 0 AS depth FROM entities e
  WHERE e.entity_key = :key AND e.project_id = :p
  UNION ALL
  SELECT e.entity_key, e.successor_key, l.depth + 1 FROM later l
  JOIN entities e ON e.entity_key = l.successor_key AND e.project_id = :p WHERE l.depth < :max_depth)
SELECT entity_key FROM later ORDER BY depth DESC LIMIT 1"""
)


@dataclass(frozen=True)
class EarlierPerson:
    """A person that a regroup left without faces, which are ``person``'s now."""

    entity_key: int
    entity_id: uuid.UUID
    person: int


async def earlier_persons(
    session: AsyncSession, project: uuid.UUID, person_keys: Sequence[int]
) -> list[EarlierPerson]:
    """The persons each of ``person_keys`` took over in a regroup, the nearest first."""
    if not person_keys:
        return []
    params = {'p': project, 'keys': sorted(set(person_keys)), 'max_depth': MAX_REGROUPS}
    rows = await session.execute(EARLIER_PERSONS, params)
    return [EarlierPerson(r.entity_key, r.entity_id, r.person) for r in rows]


async def person_now(session: AsyncSession, project: uuid.UUID, person: int) -> int:
    """The person that holds ``person``'s faces after every regroup since (itself when none moved them)."""
    params = {'p': project, 'key': person, 'max_depth': MAX_REGROUPS}
    return (await session.execute(PERSON_NOW, params)).scalar() or person


async def shareable_persons(
    session: AsyncSession, project: uuid.UUID, person_keys: Sequence[int]
) -> dict[int, uuid.UUID]:
    """The wire ids (``entity_id``) of the persons among ``person_keys`` with no opt-out row, by key."""
    if not person_keys:
        return {}
    rows = await session.execute(_SHAREABLE, {'p': project, 'keys': sorted(set(person_keys))})
    return {r.entity_key: r.entity_id for r in rows}


async def linked_person_names(
    session: AsyncSession,
    recipient: uuid.UUID,
    other_project: uuid.UUID,
    other_person_ids: Sequence[uuid.UUID],
) -> dict[uuid.UUID, str]:
    """The recipient's names, by the other library's person wire id, for the persons the recipient accepted."""
    if not other_person_ids:
        return {}
    params = {'p': recipient, 'other': other_project, 'ids': list(set(other_person_ids))}
    rows = await session.execute(NAMES_OF_LINKED, params)
    return {r.other_person_entity_id: r.name for r in rows}


# The persons that hold a face in a photo of some albums that passes the share rule: the albums' members by the
# primary key of membership_state, each photo by the primary key of photo_state, its faces by ix_faces_photo_key
# and their state by the face_state key; {rule} is the conjuncts of ``where_shared`` over ``s``, each led by AND.
_IN_ALBUMS = (
    'SELECT DISTINCT fs.person_entity_key FROM membership_state m '
    'JOIN photo_state s ON s.photo_key = m.subject_key '
    'JOIN faces f ON f.photo_key = s.photo_key '
    'JOIN face_state fs ON fs.face_key = f.face_key '
    "WHERE m.project_id = :p AND m.entity_key = ANY(:albums) AND m.subject_kind = 'photo' "
    'AND fs.person_entity_key IS NOT NULL AND fs.person_state = ANY(:states){rule}'
)
# The persons that hold a face in a photo of a whole library that passes the share rule (a partner share): each
# person of the library (``uq_entities_entity_id`` by the project) probes ``face_state`` through its person index
# until one face of a shared photo is found (the faces by their primary key, the photo by the primary key of
# photo_state). The probe is a lateral subquery with a LIMIT, which the planner does not pull up into a join
# (PostgreSQL 18, 7.2.1.5 "LATERAL Subqueries"), so the cost follows the persons, never a pass over the
# library's faces.
_IN_LIBRARY = (
    'SELECT e.entity_key AS person_entity_key FROM entities e CROSS JOIN LATERAL (SELECT 1 AS found '
    'FROM face_state fs JOIN faces f ON f.face_key = fs.face_key '
    'JOIN photo_state s ON s.photo_key = f.photo_key '
    'WHERE fs.person_entity_key = e.entity_key AND fs.person_state = ANY(:states) AND s.project_id = :p{rule} '
    "LIMIT 1) x WHERE e.project_id = :p AND e.kind = 'person'"
)
# What a person's links are (S17: ix_person_links_person).
_LINK_COLUMNS = (
    'link_key, link_id, other_project_id, other_person_entity_id, state, created_at, decided_at'
)
LINKS_OF_PERSON = text(
    f'SELECT {_LINK_COLUMNS} '  # nosec B608  constant column list
    'FROM person_links WHERE project_id = :p AND person_entity_key = :person ORDER BY link_key'
)
# One link of a person by its wire id (uq_person_links_link_id); the project and the person are checked on
# the row, so another person's link answers nothing.
LINK_OF_PERSON = text(
    f'SELECT {_LINK_COLUMNS} '  # nosec B608  constant column list
    'FROM person_links WHERE link_id = :link_id AND project_id = :p AND person_entity_key = :person'
)
_PROPOSE = text(
    'INSERT INTO person_links (project_id, person_entity_key, other_project_id, other_person_entity_id, state) '
    "VALUES (:p, :person, :other, :other_person, 'proposed')"
)


def persons_in_albums_stmt(where_shared: Sequence[str]) -> Any:
    """The statement of :func:`persons_in_albums`; the conjuncts are the share rule's, over ``photo_state s``."""
    rule = ''.join(f' AND {conjunct}' for conjunct in where_shared)
    return text(_IN_ALBUMS.format(rule=rule)).bindparams(  # nosec B608  constant text; every value is bound
        bindparam('albums', type_=_KEYS), bindparam('states', type_=ARRAY(Text()))
    )


async def persons_in_albums(
    session: AsyncSession,
    project: uuid.UUID,
    albums: Sequence[int],
    where_shared: Sequence[str],
    params: Mapping[str, Any],
) -> set[int]:
    """The persons with a face (one a person owns) in a photo of the albums that the share rule lets through."""
    bound = {**params, 'p': project, 'albums': list(albums), 'states': list(OWNING)}
    found = await session.execute(persons_in_albums_stmt(where_shared), bound)
    return {int(r.person_entity_key) for r in found}


def persons_in_library_stmt(where_shared: Sequence[str]) -> Any:
    """The statement of :func:`persons_in_library`; the conjuncts are the share rule's, over ``photo_state s``."""
    rule = ''.join(f' AND {conjunct}' for conjunct in where_shared)
    return text(_IN_LIBRARY.format(rule=rule)).bindparams(  # nosec B608  constant text; every value is bound
        bindparam('states', type_=ARRAY(Text()))
    )


async def persons_in_library(
    session: AsyncSession,
    project: uuid.UUID,
    where_shared: Sequence[str],
    params: Mapping[str, Any],
) -> set[int]:
    """The persons with a face (one a person owns) in a photo of the whole library that the share rule lets
    through: what a partner share shows."""
    bound = {**params, 'p': project, 'states': list(OWNING)}
    found = await session.execute(persons_in_library_stmt(where_shared), bound)
    return {int(r.person_entity_key) for r in found}


def _link_row(r: Any) -> LinkRow:
    return LinkRow(
        r.link_key,
        r.link_id,
        r.other_project_id,
        r.other_person_entity_id,
        r.state,
        r.created_at,
        r.decided_at,
    )


async def links_of_person(session: AsyncSession, project: uuid.UUID, person: int) -> list[LinkRow]:
    """Every link of the person, oldest first (S17)."""
    rows = await session.execute(LINKS_OF_PERSON, {'p': project, 'person': person})
    return [_link_row(r) for r in rows]


async def link_of_person(
    session: AsyncSession, project: uuid.UUID, person: int, link_id: uuid.UUID
) -> LinkRow | None:
    """The person's link with this wire id, or ``None`` when it is not theirs."""
    row = (
        await session.execute(LINK_OF_PERSON, {'p': project, 'person': person, 'link_id': link_id})
    ).first()
    return None if row is None else _link_row(row)


async def propose(
    session: AsyncSession,
    project: uuid.UUID,
    person: int,
    other_project: uuid.UUID,
    other_person: uuid.UUID,
) -> None:
    """Write a ``proposed`` link of the recipient's person to the other library's person (their library only)."""
    await session.execute(
        _PROPOSE,
        {'p': project, 'person': person, 'other': other_project, 'other_person': other_person},
    )


# A decision of the recipient on one of a person's links (ix_person_links_person: project and person lead;
# the link by its primary key). ``:from_states`` are the states the decision may start from.
_DECIDE = text(
    'UPDATE person_links SET state = :to, decided_at = now() '
    'WHERE project_id = :p AND person_entity_key = :person AND link_key = :link AND state = ANY(:from_states) '
    'RETURNING link_key'
).bindparams(bindparam('from_states', type_=ARRAY(Text())))
_OPT_OUT = text(
    'INSERT INTO person_share_optouts (project_id, person_entity_key) VALUES (:p, :person) '
    'ON CONFLICT DO NOTHING'
)
_OPT_IN = text(
    'DELETE FROM person_share_optouts WHERE project_id = :p AND person_entity_key = :person'
)
# The persons of some wire ids (uq_entities_entity_id, project first).
_PERSON_KEYS = text(
    "SELECT entity_id, entity_key FROM entities WHERE project_id = :p AND kind = 'person' AND entity_id = ANY(:ids)"
).bindparams(bindparam('ids', type_=ARRAY(UUID(as_uuid=True))))
# A photo of a shared album that holds a face of the person and passes the share rule, first in the album's order
# (the albums' members by the primary key of membership_state, ix_membership_state_position for the order).
_PHOTO_OF = (
    'SELECT m.entity_key AS album, p.image_id FROM membership_state m '
    'JOIN photo_state s ON s.photo_key = m.subject_key '
    'JOIN photos p ON p.photo_key = s.photo_key '
    'JOIN faces f ON f.photo_key = s.photo_key '
    'JOIN face_state fs ON fs.face_key = f.face_key '
    "WHERE m.project_id = :p AND m.entity_key = ANY(:albums) AND m.subject_kind = 'photo' "
    'AND fs.person_entity_key = :person AND fs.person_state = ANY(:states){rule} '
    'ORDER BY m.entity_key, m.position, m.subject_key LIMIT 1'
)


async def person_keys(
    session: AsyncSession, project: uuid.UUID, person_ids: Sequence[uuid.UUID]
) -> dict[uuid.UUID, int]:
    """The keys of the project's persons with those wire ids; an id that is no person is absent."""
    if not person_ids:
        return {}
    rows = await session.execute(_PERSON_KEYS, {'p': project, 'ids': list(set(person_ids))})
    return {r.entity_id: int(r.entity_key) for r in rows}


# A photo of the whole library that holds a face of the person and passes the share rule (a partner share): the
# person's faces by their index, each photo by the primary key of photo_state; the first found is the answer.
_PHOTO_OF_IN_LIBRARY = (
    'SELECT p.image_id FROM face_state fs JOIN faces f ON f.face_key = fs.face_key '
    'JOIN photo_state s ON s.photo_key = f.photo_key JOIN photos p ON p.photo_key = s.photo_key '
    'WHERE fs.person_entity_key = :person AND fs.person_state = ANY(:states) AND s.project_id = :p{rule} LIMIT 1'
)


def photo_of_person_in_library_stmt(where_shared: Sequence[str]) -> Any:
    """The statement of :func:`photo_of_person_in_library`; the conjuncts are the share rule's."""
    rule = ''.join(f' AND {conjunct}' for conjunct in where_shared)
    return text(_PHOTO_OF_IN_LIBRARY.format(rule=rule)).bindparams(  # nosec B608  constant text; every value is bound
        bindparam('states', type_=ARRAY(Text()))
    )


async def photo_of_person_in_library(
    session: AsyncSession,
    project: uuid.UUID,
    person: int,
    where_shared: Sequence[str],
    params: Mapping[str, Any],
) -> uuid.UUID | None:
    """The ``image_id`` of a photo of the library that shows the person and passes the share rule, or ``None``."""
    bound = {**params, 'p': project, 'person': person, 'states': list(OWNING)}
    row = (await session.execute(photo_of_person_in_library_stmt(where_shared), bound)).first()
    return None if row is None else row.image_id


def photo_of_person_stmt(where_shared: Sequence[str]) -> Any:
    """The statement of :func:`photo_of_person`; the conjuncts are the share rule's, over ``photo_state s``."""
    rule = ''.join(f' AND {conjunct}' for conjunct in where_shared)
    return text(_PHOTO_OF.format(rule=rule)).bindparams(  # nosec B608  constant text; every value is bound
        bindparam('albums', type_=_KEYS), bindparam('states', type_=ARRAY(Text()))
    )


async def photo_of_person(
    session: AsyncSession,
    project: uuid.UUID,
    albums: Sequence[int],
    person: int,
    where_shared: Sequence[str],
    params: Mapping[str, Any],
) -> tuple[int, uuid.UUID] | None:
    """A photo of one of the albums that shows the person and passes the share rule, the first in the albums'
    order: the album's key and the photo's ``image_id``; ``None`` when no shared photo shows them."""
    statement = photo_of_person_stmt(where_shared)
    bound = {
        **params,
        'p': project,
        'albums': list(albums),
        'person': person,
        'states': list(OWNING),
    }
    row = (await session.execute(statement, bound)).first()
    return None if row is None else (int(row.album), row.image_id)


async def decide(
    session: AsyncSession,
    project: uuid.UUID,
    person: int,
    link: int,
    to_state: str,
    from_states: Sequence[str],
) -> bool:
    """Move the person's link to ``to_state`` when it is in one of ``from_states``; whether it moved."""
    params = {
        'p': project, 'person': person, 'link': link, 'to': to_state, 'from_states': list(from_states),
    }  # fmt: skip
    return (await session.execute(_DECIDE, params)).first() is not None


async def set_optout(
    session: AsyncSession, project: uuid.UUID, person: int, *, never_share: bool
) -> None:
    """Mark the person never-share, or take the mark off."""
    await session.execute(_OPT_OUT if never_share else _OPT_IN, {'p': project, 'person': person})
