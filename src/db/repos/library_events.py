"""Statements of the events job and of the places the library settings name.

Every function takes a session already inside ``project_tx`` and never commits. The reads of the
events lists are in :mod:`src.db.repos.library_event_reads`.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, DateTime, Integer, bindparam, text

from src.db.models.library_advanced import EventDetail
from src.db.repos import settings as settings_repo
from src.db.repos.upserts import upsert_distinct
from src.db.rowcount import rows_affected
from src.domain.location_policy import position_within, serves_places, serves_towns


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

LOCAL_MIN = dt.datetime.min.replace(tzinfo=dt.UTC).replace(tzinfo=None)
LOCAL_MAX = dt.datetime.max.replace(tzinfo=dt.UTC).replace(tzinfo=None)
_KEYS = ARRAY(BigInteger())

# The next photos of a time range in timeline order (``ix_photo_state_taken``, read forwards).
# row-comparison keyset kept: baselined in rls_leakproof.txt with its plan test; the range form (queries.keyset.range_after) changes the plan and needs a plan test against PostgreSQL first
_SHOTS = text(
    """SELECT photo_key, taken_utc, taken_local, lat, lon FROM photo_state
WHERE project_id = :p AND taken_local IS NOT NULL AND trashed_at IS NULL
  AND taken_local >= :lo AND taken_local <= :hi AND (taken_local, photo_key) > (:after_local, :after_key)
ORDER BY taken_local, photo_key LIMIT :n"""
).bindparams(
    bindparam('lo', type_=DateTime()),
    bindparam('hi', type_=DateTime()),
    bindparam('after_local', type_=DateTime()),
)
# The time span of a set of photos (the primary key of ``photo_state``).
_SPAN = text(
    """SELECT min(taken_local) AS lo, max(taken_local) AS hi FROM photo_state
WHERE photo_key = ANY(:keys) AND taken_local IS NOT NULL"""
).bindparams(bindparam('keys', type_=_KEYS))
# The events and trips whose span touches a range (``ix_event_details_range``).
_OVERLAPPING = text(
    """SELECT d.entity_key, e.kind, d.start_local, d.end_local
FROM event_details d JOIN entities e ON e.entity_key = d.entity_key
WHERE d.project_id = :p AND d.start_local <= :hi AND d.end_local >= :lo"""
).bindparams(bindparam('lo', type_=DateTime()), bindparam('hi', type_=DateTime()))
# The photos an analyser linked to the entities (the primary key of ``entity_edges``).
_MEMBERS = text(
    """SELECT entity_key, subject_key FROM entity_edges
WHERE entity_key = ANY(:entities) AND subject_kind = 'photo' AND analyser_id = :analyser"""
).bindparams(bindparam('entities', type_=_KEYS))
_DELETE_EDGES = text(
    """DELETE FROM entity_edges e USING unnest(CAST(:entities AS bigint[]), CAST(:photos AS bigint[])) AS u(en, ph)
WHERE e.entity_key = u.en AND e.subject_kind = 'photo' AND e.subject_key = u.ph
  AND e.analyser_id = :analyser"""
)
# The events and trips a person has claims on: any claim row on the entity, live or withdrawn (``ix_claims_entity``;
# the log is append-only, so the delete of such an entity is refused), a note (the primary key of ``entity_state``)
# or a calendar match a person decided, accepted or rejected (``ix_calendar_matches_event_entity_key``: deleting the
# event would drop the row and let the matcher suggest the pair again); a match the machine accepted pins nothing.
# An event or trip a memory names (``memory_details.event_entity_key``, ``ix_memory_details_event``) is pinned when
# the memory is saved (the primary key of ``entity_state``) or has any claim row (``ix_claims_entity``): the rule
# the memories clean-up keeps a memory by, so a re-key never leaves a kept memory without its event.
PINNED_SQL = text(
    """SELECT subject_entity_key AS entity_key FROM claims WHERE subject_entity_key = ANY(:keys)
UNION
SELECT entity_key FROM entity_state WHERE entity_key = ANY(:keys) AND note IS NOT NULL
UNION
SELECT event_entity_key FROM calendar_matches WHERE event_entity_key = ANY(:keys) AND state IN ('accepted', 'rejected') AND decided_by IS DISTINCT FROM 'auto'
UNION
SELECT d.event_entity_key FROM memory_details d
WHERE d.event_entity_key = ANY(:keys)
  AND (EXISTS (SELECT 1 FROM entity_state s WHERE s.entity_key = d.entity_key AND s.state = 'saved')
       OR EXISTS (SELECT 1 FROM claims c WHERE c.subject_entity_key = d.entity_key))"""
).bindparams(bindparam('keys', type_=_KEYS))
_DELETE_ENTITIES = text(
    'DELETE FROM entities WHERE project_id = :p AND entity_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=_KEYS))
# The places of photos grouped by a caller's group number: the place columns with their counts.
_PLACES = text(
    """SELECT g.grp, pp.country_code, pp.admin1, pp.locality, count(*) AS n
FROM unnest(CAST(:photos AS bigint[]), CAST(:groups AS bigint[])) AS g(photo, grp)
JOIN photo_places pp ON pp.photo_key = g.photo
WHERE pp.country_code IS NOT NULL
GROUP BY g.grp, pp.country_code, pp.admin1, pp.locality"""
)
_TOWN_CENTRE = text('SELECT lat, lon FROM geo_places WHERE geonames_id = :id')
TOWN_COUNTRY_SQL = text('SELECT country_code FROM geo_places WHERE geonames_id = :id')
_AREA_CENTRE = text(
    """SELECT avg(s.lat) AS lat, avg(s.lon) AS lon FROM photo_places pp
JOIN photo_state s ON s.photo_key = pp.photo_key AND s.project_id = :p
WHERE pp.project_id = :p AND pp.country_code = :country AND (CAST(:admin1 AS text) IS NULL OR pp.admin1 = :admin1)
  AND s.lat IS NOT NULL AND s.trashed_at IS NULL"""
)
_LOCALITY_NAMES = text(
    'SELECT geonames_id, name FROM geo_places WHERE geonames_id = ANY(:ids)'
).bindparams(bindparam('ids', type_=ARRAY(Integer())))


@dataclass(frozen=True)
class ShotRow:
    photo_key: int
    taken_utc: dt.datetime | None
    taken_local: dt.datetime
    lat: float | None
    lon: float | None


@dataclass(frozen=True)
class StoredSpan:
    """An event or trip as stored: its key, kind and local span."""

    entity_key: int
    kind: str
    start_local: dt.datetime
    end_local: dt.datetime


@dataclass(frozen=True)
class PlaceCount:
    group: int
    country: str
    admin1: str | None
    locality: str | None
    n: int


async def shot_rows(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    lo: dt.datetime,
    hi: dt.datetime,
    after: tuple[dt.datetime, int],
    limit: int,
) -> list[ShotRow]:
    """The next ``limit`` photos of the local time range ``lo`` to ``hi`` past ``after`` (a local
    time and a photo key), in timeline order. Trashed photos and photos with no time are absent."""
    rows = await session.execute(
        _SHOTS,
        {
            'p': project,
            'lo': lo,
            'hi': hi,
            'after_local': after[0],
            'after_key': after[1],
            'n': limit,
        },
    )
    return [ShotRow(r.photo_key, r.taken_utc, r.taken_local, r.lat, r.lon) for r in rows]


async def span_of(
    session: AsyncSession, photo_keys: Sequence[int]
) -> tuple[dt.datetime, dt.datetime] | None:
    """The earliest and latest local time among the photos that have one; ``None`` when none has."""
    row = (await session.execute(_SPAN, {'keys': sorted(set(photo_keys))})).one()
    return None if row.lo is None else (row.lo, row.hi)


async def overlapping(
    session: AsyncSession, project: uuid.UUID, lo: dt.datetime, hi: dt.datetime
) -> list[StoredSpan]:
    """The stored events and trips whose span touches ``lo`` to ``hi``."""
    rows = await session.execute(_OVERLAPPING, {'p': project, 'lo': lo, 'hi': hi})
    return [StoredSpan(r.entity_key, r.kind, r.start_local, r.end_local) for r in rows]


async def members_of(
    session: AsyncSession, entity_keys: Sequence[int], analyser_id: int
) -> dict[int, set[int]]:
    """The photos each entity holds through edges of ``analyser_id``."""
    out: dict[int, set[int]] = {k: set() for k in entity_keys}
    if not entity_keys:
        return out
    rows = await session.execute(
        _MEMBERS, {'entities': sorted(set(entity_keys)), 'analyser': analyser_id}
    )
    for r in rows:
        out[r.entity_key].add(r.subject_key)
    return out


async def delete_edges(
    session: AsyncSession, pairs: Sequence[tuple[int, int]], analyser_id: int
) -> int:
    """Remove the (entity, photo) edges of ``analyser_id``; the rows removed."""
    if not pairs:
        return 0
    result = await session.execute(
        _DELETE_EDGES,
        {
            'entities': [e for e, _p in pairs],
            'photos': [p for _e, p in pairs],
            'analyser': analyser_id,
        },
    )
    return rows_affected(result)


async def pinned_among(session: AsyncSession, entity_keys: Sequence[int]) -> frozenset[int]:
    """The entities among ``entity_keys`` that carry something of a person's: any claim on them (live
    or withdrawn), a note, a calendar match a person decided or a saved memory (or one with a claim) made from them. One statement for the whole set."""
    if not entity_keys:
        return frozenset()
    rows = await session.execute(PINNED_SQL, {'keys': sorted(set(entity_keys))})
    return frozenset(r.entity_key for r in rows)


async def delete_entities(
    session: AsyncSession, project: uuid.UUID, entity_keys: Sequence[int]
) -> None:
    """Delete events or trips; their details, edges and memberships go with them (cascade). The
    caller holds the entities (rank 4)."""
    if entity_keys:
        await session.execute(_DELETE_ENTITIES, {'p': project, 'keys': sorted(set(entity_keys))})


# The stored labels of these events and trips, by the primary key of ``event_details``.
_CLEAR_LABELS = text(
    'UPDATE event_details SET place_label = NULL WHERE entity_key = ANY(:keys) AND place_label IS NOT NULL'
).bindparams(bindparam('keys', type_=_KEYS))


async def clear_labels(session: AsyncSession, entity_keys: Sequence[int]) -> int:
    """Take the place label off these events and trips; the rows changed."""
    if not entity_keys:
        return 0
    result = await session.execute(_CLEAR_LABELS, {'keys': sorted(set(entity_keys))})
    return rows_affected(result)


async def write_details(
    session: AsyncSession,
    project: uuid.UUID,
    rows: Sequence[Mapping[str, Any]],
    labelled_under: str,
) -> int:
    """Upsert ``event_details`` rows (``entity_key`` and the model's other columns); the rows
    changed. A row that holds the same values writes nothing. The centre and label follow the policy of this
    transaction: ``labelled_under`` is the one the labels were made under, and a label that may be finer
    than the current one is left out."""
    policy = await settings_repo.location_policy_for_write(session, project)
    rows = [_within(row, policy, labelled_under) for row in rows]
    return await upsert_distinct(
        session,
        EventDetail,
        [{'project_id': project, **r} for r in rows],
        key=('entity_key',),
    )


def _within(row: Mapping[str, Any], policy: str, labelled_under: str) -> dict[str, Any]:
    centre = position_within(row.get('centre_lat'), row.get('centre_lon'), policy)
    lat, lon = (None, None) if centre is None else centre
    named = serves_towns(policy) or (serves_places(policy) and labelled_under == policy)
    kept = (
        {'place_label': row.get('place_label') if named else None} if 'place_label' in row else {}
    )
    at = {'centre_lat': lat, 'centre_lon': lon} if 'centre_lat' in row else {}
    return {**row, **at, **kept}


async def place_counts(
    session: AsyncSession, photos: Sequence[int], groups: Sequence[int]
) -> list[PlaceCount]:
    """How many photos of each group (``groups[i]`` is the group of ``photos[i]``) lie in each place
    the place job found, in one statement."""
    if not photos:
        return []
    rows = await session.execute(_PLACES, {'photos': list(photos), 'groups': list(groups)})
    return [PlaceCount(r.grp, r.country_code, r.admin1, r.locality, r.n) for r in rows]


async def town_centre(session: AsyncSession, geonames_id: int) -> tuple[float, float] | None:
    """The position of a town of the data set."""
    row = (await session.execute(_TOWN_CENTRE, {'id': geonames_id})).first()
    return None if row is None else (row.lat, row.lon)


async def town_country(session: AsyncSession, geonames_id: int) -> str | None:
    """The country code of a town of the data set, ``None`` when the data set lacks it."""
    return (await session.execute(TOWN_COUNTRY_SQL, {'id': geonames_id})).scalar_one_or_none()


async def area_centre(
    session: AsyncSession, project: uuid.UUID, country: str, admin1: str | None
) -> tuple[float, float] | None:
    """The mean position of the library's photos in a country or first-level region."""
    row = (
        await session.execute(_AREA_CENTRE, {'p': project, 'country': country, 'admin1': admin1})
    ).first()
    return None if row is None or row.lat is None else (float(row.lat), float(row.lon))


async def locality_names(session: AsyncSession, geonames_ids: Sequence[int]) -> dict[int, str]:
    """The name of each town of the data set among ``geonames_ids``; an id the data set lacks is
    absent."""
    wanted = sorted(set(geonames_ids))
    if not wanted:
        return {}
    rows = await session.execute(_LOCALITY_NAMES, {'ids': wanted})
    return {r.geonames_id: r.name for r in rows}
