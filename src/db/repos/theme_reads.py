"""Reads of the theme memories: the photos a theme meaning stored as matches, grouped by the people in them,
by the place they were taken, or not at all, and the photos of one such group.

A theme memory reads the stored matches of a meaning (``membership_state`` of the meaning entity, folded
with a person's removals); nothing here searches a vector. Every function takes a session inside
``project_tx`` and the eligibility conjuncts of :mod:`src.services.library.memories.eligibility` (``where``
over ``photo_state s`` with their bound ``params``), so no statement here decides eligibility itself.

Statements and the index each uses (the plan tests are ``tests/db/test_theme_plans.py``):

* T1 ``person_groups``: ``pk_membership_state`` (the meanings' matches), then per photo in scope
  ``ix_faces_photo_key`` and the primary key of ``face_state`` (a grouped lateral, so the planner cannot
  hash-join a scan of every face), and the primary keys of ``photo_state`` and ``entity_state``.
* T2 ``place_groups``: ``pk_membership_state``, the primary keys of ``photo_state`` and ``photo_places``.
* T3 ``generic_groups``: ``pk_membership_state`` and the primary key of ``photo_state``.
* T4 ``scoped_photos``: ``pk_membership_state`` for the meaning's photos and, for a person,
  ``ix_face_state_person_entity_key`` or, for a place, the primary key of ``photo_places``.

A place group is the finest place a photo has: a town (``locality:<geonames id>``), else a region
(``admin1:<country>.<code>``, photos with no town), else a country (photos with neither). The groups do
not overlap, so a place memory holds one place's own photos.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.repos.library_memory_reads import and_conjuncts
from src.domain.place_keys import admin1_key, country_key, locality_key, parse_place_key


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

OWNING = ('assigned', 'confirmed')
_MEANING_PHOTOS = 'FROM membership_state m JOIN photo_state s ON s.photo_key = m.subject_key '  # nosec B608  constant fragments


@dataclass(frozen=True)
class Group:
    """The eligible matches of one meaning that share a person or a place, with their date range."""

    meaning_key: int
    n: int
    first_taken: dt.datetime
    last_taken: dt.datetime
    person_key: int | None = None
    person_name: str | None = None
    place: str | None = None
    country: str | None = None
    admin1: str | None = None
    locality: str | None = None


async def person_groups(
    session: AsyncSession,
    project: uuid.UUID,
    meaning_keys: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
    *,
    min_photos: int,
    top: int,
) -> list[Group]:
    """T1: for each meaning, the named, shown people with at least ``min_photos`` of its eligible matches,
    the ``top`` with most photos first."""
    if not meaning_keys:
        return []
    sql = (
        'WITH g AS (SELECT m.entity_key AS meaning_key, pp.person_key, '  # nosec B608  constant fragments; values are bound
        'es.name AS person_name, count(DISTINCT m.subject_key) AS n, '
        'min(s.taken_local) AS first_taken, max(s.taken_local) AS last_taken '
        f'{_MEANING_PHOTOS}'
        # The grouped lateral is evaluated once per photo in scope (it cannot be flattened into a
        # join), so the faces are read by ix_faces_photo_key and the primary key of face_state, never
        # by a scan of every face of the library.
        'JOIN LATERAL (SELECT fs.person_entity_key AS person_key FROM faces f '
        'JOIN face_state fs ON fs.face_key = f.face_key '
        'WHERE f.photo_key = m.subject_key AND fs.person_state = ANY(:owning) '
        'GROUP BY fs.person_entity_key) pp ON true '
        'JOIN entity_state es ON es.entity_key = pp.person_key '
        "WHERE m.entity_key = ANY(CAST(:meanings AS bigint[])) AND m.subject_kind = 'photo' "
        'AND m.project_id = :project '
        "AND es.kind = 'person' AND es.name IS NOT NULL AND es.merged_into IS NULL AND NOT es.hidden"
        f'{and_conjuncts(where)} '
        'GROUP BY m.entity_key, pp.person_key, es.name HAVING count(DISTINCT m.subject_key) >= :min) '
        'SELECT meaning_key, person_key, person_name, n, first_taken, last_taken FROM '
        '(SELECT g.*, row_number() OVER (PARTITION BY meaning_key ORDER BY n DESC, person_key) AS rn '
        'FROM g) r WHERE rn <= :top ORDER BY meaning_key, rn'
    )
    rows = await session.execute(
        text(sql),
        {
            **params,
            'meanings': sorted(set(meaning_keys)),
            'project': project,
            'owning': list(OWNING),
            'min': min_photos,
            'top': top,
        },
    )
    return [Group(**dict(r._mapping)) for r in rows]


def place_of(country: str, admin1: str | None, geonames_id: int | None) -> str:
    """The place filter value of a group: the town, else the region, else the country."""
    if geonames_id is not None:
        return locality_key(geonames_id)
    if admin1 is not None:
        return admin1_key(country, admin1)
    return country_key(country)


async def place_groups(
    session: AsyncSession,
    project: uuid.UUID,
    meaning_keys: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
    *,
    min_photos: int,
    top: int,
) -> list[Group]:
    """T2: for each meaning, the places (country, region and town) with at least ``min_photos`` of its
    eligible matches, the ``top`` with most photos first."""
    if not meaning_keys:
        return []
    sql = (
        'WITH g AS (SELECT m.entity_key AS meaning_key, pp.country_code, pp.admin1, '  # nosec B608  constant fragments; values are bound
        'pp.geonames_id, max(pp.locality) AS locality, count(*) AS n, '
        'min(s.taken_local) AS first_taken, max(s.taken_local) AS last_taken '
        f'{_MEANING_PHOTOS}'
        'JOIN photo_places pp ON pp.photo_key = m.subject_key '
        "WHERE m.entity_key = ANY(CAST(:meanings AS bigint[])) AND m.subject_kind = 'photo' "
        f'AND m.project_id = :project AND pp.country_code IS NOT NULL{and_conjuncts(where)} '
        'GROUP BY m.entity_key, pp.country_code, pp.admin1, pp.geonames_id HAVING count(*) >= :min) '
        'SELECT meaning_key, country_code, admin1, geonames_id, locality, n, first_taken, last_taken '
        'FROM (SELECT g.*, row_number() OVER (PARTITION BY meaning_key '
        'ORDER BY n DESC, country_code, admin1, geonames_id) AS rn FROM g) r '
        'WHERE rn <= :top ORDER BY meaning_key, rn'
    )
    rows = await session.execute(
        text(sql),
        {
            **params,
            'meanings': sorted(set(meaning_keys)),
            'project': project,
            'min': min_photos,
            'top': top,
        },
    )
    return [
        Group(
            r.meaning_key,
            r.n,
            r.first_taken,
            r.last_taken,
            place=place_of(r.country_code, r.admin1, r.geonames_id),
            country=r.country_code,
            admin1=r.admin1,
            locality=r.locality,
        )
        for r in rows
    ]


async def generic_groups(
    session: AsyncSession,
    project: uuid.UUID,
    meaning_keys: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
) -> list[Group]:
    """T3: for each meaning, how many of its matches are eligible and the date range they span."""
    if not meaning_keys:
        return []
    sql = (
        'SELECT m.entity_key AS meaning_key, count(*) AS n, min(s.taken_local) AS first_taken, '  # nosec B608  constant fragments; values are bound
        f'max(s.taken_local) AS last_taken {_MEANING_PHOTOS}'
        "WHERE m.entity_key = ANY(CAST(:meanings AS bigint[])) AND m.subject_kind = 'photo' "
        f'AND m.project_id = :project{and_conjuncts(where)} GROUP BY m.entity_key'
    )
    rows = await session.execute(
        text(sql), {**params, 'meanings': sorted(set(meaning_keys)), 'project': project}
    )
    return [Group(**dict(r._mapping)) for r in rows]


def _place_condition(place: str) -> tuple[str, dict[str, Any]]:
    """The test of ``photo_places pp`` that holds exactly the photos :func:`place_groups` groups under
    ``place``."""
    key = parse_place_key(place)
    if key.level == 'locality':
        return 'pp.geonames_id = :place_geonames', {'place_geonames': key.geonames_id}
    if key.level == 'admin1':
        test = (
            'pp.country_code = :place_country AND pp.admin1 = :place_admin1 '
            'AND pp.geonames_id IS NULL'
        )
        return test, {'place_country': key.country, 'place_admin1': key.admin1}
    return (
        'pp.country_code = :place_country AND pp.admin1 IS NULL AND pp.geonames_id IS NULL',
        {'place_country': key.country},
    )


async def scoped_photos(
    session: AsyncSession,
    project: uuid.UUID,
    meaning_key: int,
    *,
    person_key: int | None,
    place: str | None,
    where: Sequence[str],
    params: Mapping[str, Any],
    limit: int,
) -> list[int]:
    """T4: the eligible matches of one meaning that hold a face of ``person_key`` or were taken at
    ``place`` (exactly one of the two), oldest first, at most ``limit``."""
    binds: dict[str, Any] = {**params, 'meaning': meaning_key, 'project': project, 'limit': limit}
    if person_key is not None:
        scope = (
            's.photo_key IN (SELECT f.photo_key FROM face_state fs JOIN faces f '
            'ON f.face_key = fs.face_key WHERE fs.person_entity_key = :person '
            'AND fs.person_state = ANY(:owning))'
        )
        binds |= {'person': person_key, 'owning': list(OWNING)}
    elif place is not None:
        test, more = _place_condition(place)
        scope = (
            'EXISTS (SELECT 1 FROM photo_places pp WHERE pp.photo_key = s.photo_key AND '
            + test  # nosec B608  constant fragments; values are bound
            + ')'
        )
        binds |= more
    else:
        msg = 'a scoped read needs a person or a place'
        raise ValueError(msg)
    sql = (
        f'SELECT s.photo_key {_MEANING_PHOTOS}'  # nosec B608  constant fragments; values are bound
        "WHERE m.entity_key = :meaning AND m.subject_kind = 'photo' AND m.project_id = :project "
        f'AND {scope}{and_conjuncts(where)} ORDER BY s.taken_local, s.photo_key LIMIT :limit'
    )
    rows = await session.execute(text(sql), binds)
    return [int(k) for k in rows.scalars()]
