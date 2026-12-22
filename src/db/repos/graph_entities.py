"""The entities the graph build makes (``knowledge_graph_plan.md`` sections 6.1, 6.3 and statement G17).

Every function takes a session already inside ``project_tx``. A machine entity is made through
:func:`~src.db.repos.gallery_state.create_machine_entities` with the stage's analyser, and carries one details row.

*Holidays*: a ``holiday_details`` row that carries the holiday key. The key is unique in the project
(``uq_holiday_details_key``), so a holiday seen again in a later build resolves to the entity it already has.

*Places*: a gazetteer place (kind ``place``, one per place key) and a frequent place (kind ``frequent_place``: ``home``,
``work`` or ``frequent``) carry one ``place_details`` row. The reads are index scans: ``ix_place_details_kind`` lists a
project's places of some kinds, and a frequent place's gazetteer place is read through ``ix_entity_relations_src`` and
the primary key of ``place_details``.

*Groups*: a social group (kind ``social_group``) carries one ``group_details`` row and its ``member`` rows; the stored
groups are read with their members in one statement (``ix_group_details_list``, ``ix_entity_relations_src``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import ARRAY, BigInteger, bindparam, select, text
from sqlalchemy.dialects.postgresql import UUID

from src.db.models.library_graph import GroupDetail, HolidayDetail, PlaceDetail
from src.db.repos import settings as settings_repo
from src.db.repos.gallery_state import create_machine_entities
from src.db.repos.upserts import upsert_distinct
from src.domain.graph_places import FREQUENT, GAZETTEER_KINDS, HOME, WORK, PlaceFact, StoredPlace
from src.domain.location_policy import COARSE_DECIMALS, position_within, serves_places, serves_towns
from src.domain.place_keys import parse_place_key


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

HOLIDAY: Final = 'holiday'


HOLIDAY_ENTITIES = select(HolidayDetail.holiday_key, HolidayDetail.entity_key).where(
    HolidayDetail.project_id == bindparam('p', type_=UUID(as_uuid=True))
)
"""The holiday key and entity key of every holiday the project holds (G17; ``uq_holiday_details_key``)."""


async def holiday_entities(session: AsyncSession, project: uuid.UUID) -> dict[str, int]:
    """Holiday key to entity key for every holiday the project holds."""
    rows = await session.execute(HOLIDAY_ENTITIES, {'p': project})
    return {r.holiday_key: r.entity_key for r in rows}


async def ensure_holidays(
    session: AsyncSession,
    project: uuid.UUID,
    analyser_id: int,
    wanted: Mapping[str, tuple[str, str, str | None]],
) -> dict[str, int]:
    """Entity key for each wanted holiday key, creating the missing ones. ``wanted`` maps a holiday key to its
    ``(name, country, subdivision)``. Returns the entity key of every wanted key."""
    known = await holiday_entities(session, project)
    missing = [key for key in wanted if key not in known]
    if missing:
        refs = await create_machine_entities(
            session,
            project,
            HOLIDAY,
            [(wanted[key][0], {'analyser_id': analyser_id}) for key in missing],
        )
        session.add_all(
            HolidayDetail(
                entity_key=ref.entity_key,
                project_id=project,
                analyser_id=analyser_id,
                holiday_key=key,
                country_code=wanted[key][1],
                subdivision=wanted[key][2],
            )
            for key, ref in zip(missing, refs, strict=True)
        )
        await session.flush()
        known.update({key: ref.entity_key for key, ref in zip(missing, refs, strict=True)})
    return {key: known[key] for key in wanted}


FREQUENT_KINDS: Final = (HOME, WORK, FREQUENT)
_KEYS = ARRAY(BigInteger())

# G17, gazetteer places: the place key and entity of every place of the project (``ix_place_details_kind``)
GAZETTEER_SQL = text(
    'SELECT entity_key, place_key FROM place_details '
    'WHERE project_id = :p AND place_kind = ANY(:kinds) ORDER BY entity_key'
)
# G17, frequent places: each with the gazetteer place it lies within (``ix_entity_relations_src``, primary key of
# ``place_details``)
FREQUENT_SQL = text(
    'SELECT d.entity_key, d.place_kind, d.centre_lat, d.centre_lon, d.radius_m, d.first_seen, d.last_seen, '
    'd.visit_days, d.active_from, d.active_to, d.source, g.place_key AS within '
    'FROM place_details d '
    "LEFT JOIN entity_relations r ON r.project_id = :p AND r.relation = 'within' AND r.src_key = d.entity_key "
    'LEFT JOIN place_details g ON g.entity_key = r.dst_key '
    'WHERE d.project_id = :p AND d.place_kind = ANY(:kinds) AND d.centre_lat IS NOT NULL '
    'ORDER BY d.entity_key'
)
FORGET_SQL = text(
    'UPDATE place_details SET centre_lat = NULL, centre_lon = NULL, radius_m = NULL '
    'WHERE project_id = :p AND entity_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=_KEYS))


_DROP_CENTRES = text(
    'UPDATE place_details SET centre_lat = NULL, centre_lon = NULL, radius_m = NULL '
    'WHERE project_id = :p AND centre_lat IS NOT NULL'
)
_ROUND_CENTRES = text(
    'UPDATE place_details SET centre_lat = round(centre_lat::numeric, :decimals)::float8, '
    'centre_lon = round(centre_lon::numeric, :decimals)::float8 '
    'WHERE project_id = :p AND centre_lat IS NOT NULL '
    'AND (centre_lat, centre_lon) IS DISTINCT FROM '
    '(round(centre_lat::numeric, :decimals)::float8, round(centre_lon::numeric, :decimals)::float8)'
)


async def limit_centres(session: AsyncSession, project: uuid.UUID, policy: str) -> None:
    """The stored centres of the project's places as ``policy`` allows (the location purge; by the project
    column of ``ix_place_details_kind``): none under ``drop``, rounded under ``store_coarse``, untouched under
    ``store``. The next graph run works them out again from the positions the photos then have."""
    if serves_towns(policy):
        return
    if serves_places(policy):
        await session.execute(_ROUND_CENTRES, {'p': project, 'decimals': COARSE_DECIMALS})
    else:
        await session.execute(_DROP_CENTRES, {'p': project})


async def place_entities(session: AsyncSession, project: uuid.UUID) -> dict[str, int]:
    """G17: the entity of every gazetteer place of the project, by place key."""
    rows = await session.execute(GAZETTEER_SQL, {'p': project, 'kinds': list(GAZETTEER_KINDS)})
    return {str(r.place_key): int(r.entity_key) for r in rows}


def _country_of(within: str | None) -> str | None:
    if within is None:
        return None
    parsed = parse_place_key(within)
    return None if parsed.level == 'locality' else parsed.country


async def frequent_places(session: AsyncSession, project: uuid.UUID) -> list[StoredPlace]:
    """G17: the frequent places of the project (homes, work places and the others) that still hold a position."""
    rows = await session.execute(FREQUENT_SQL, {'p': project, 'kinds': list(FREQUENT_KINDS)})
    return [
        StoredPlace(
            int(r.entity_key),
            PlaceFact(
                kind=r.place_kind,
                centre=(float(r.centre_lat), float(r.centre_lon)),
                radius_m=None if r.radius_m is None else float(r.radius_m),
                first_seen=r.first_seen,
                last_seen=r.last_seen,
                visit_days=int(r.visit_days),
                active_from=r.active_from,
                active_to=r.active_to,
                source=r.source,
                within=r.within,
                country=_country_of(r.within),
            ),
        )
        for r in rows
    ]


async def create_places(
    session: AsyncSession,
    project: uuid.UUID,
    kind: str,
    analyser_id: int,
    names: Sequence[tuple[str | None, int | None]],
) -> list[int]:
    """New machine entities of ``kind`` (``place`` or ``frequent_place``), each ``(name, geonames id)``; their keys
    in the order given."""
    refs = await create_machine_entities(
        session,
        project,
        kind,
        [
            (name, {'analyser_id': analyser_id, **({} if gid is None else {'geonames_id': gid})})
            for name, gid in names
        ],
    )
    return [ref.entity_key for ref in refs]


def _centre_within(row: Mapping[str, Any], policy: str) -> dict[str, Any]:
    if 'centre_lat' not in row:
        return dict(row)
    centre = position_within(row['centre_lat'], row.get('centre_lon'), policy)
    if centre is None:
        return {**row, 'centre_lat': None, 'centre_lon': None, 'radius_m': None}
    return {**row, 'centre_lat': centre[0], 'centre_lon': centre[1]}


async def write_place_details(
    session: AsyncSession, project: uuid.UUID, rows: Sequence[Mapping[str, Any]]
) -> int:
    """Upsert ``place_details`` rows (``entity_key``, ``analyser_id`` and the columns of the model); the rows
    inserted or changed. A row that holds the same values writes nothing. A centre is stored as the location
    policy of this transaction allows, whatever the policy its build started under."""
    policy = await settings_repo.location_policy_for_write(session, project)
    return await upsert_distinct(
        session,
        PlaceDetail,
        [{'project_id': project, **_centre_within(row, policy)} for row in rows],
        key=('entity_key',),
    )


async def forget_positions(
    session: AsyncSession, project: uuid.UUID, entity_keys: Sequence[int]
) -> None:
    """Clear the centre and radius of places a person's claim keeps alive, so no position stays under the ``drop``
    location policy."""
    if entity_keys:
        await session.execute(FORGET_SQL, {'p': project, 'keys': sorted(set(entity_keys))})


SOCIAL_GROUP: Final = 'social_group'
# G17, groups: each stored group with its member persons (the ``member`` rows by ``ix_entity_relations_src``)
GROUPS_SQL = text(
    'SELECT d.entity_key, d.level, '
    'coalesce(array_agg(r.dst_key ORDER BY r.dst_key) FILTER (WHERE r.dst_key IS NOT NULL), '
    "CAST('{}' AS bigint[])) AS members "
    'FROM group_details d '
    "LEFT JOIN entity_relations r ON r.project_id = :p AND r.relation = 'member' AND r.src_key = d.entity_key "
    'WHERE d.project_id = :p GROUP BY d.entity_key, d.level ORDER BY d.entity_key'
)


@dataclass(frozen=True)
class StoredGroup:
    """A stored group: its entity, the persons it has ``member`` rows to and the hierarchy level it was cut at."""

    entity_key: int
    members: frozenset[int]
    level: int


async def groups(session: AsyncSession, project: uuid.UUID) -> list[StoredGroup]:
    """G17: the social groups of the project with their stored members."""
    rows = await session.execute(GROUPS_SQL, {'p': project})
    return [
        StoredGroup(int(r.entity_key), frozenset(int(m) for m in r.members), int(r.level))
        for r in rows
    ]


async def create_groups(
    session: AsyncSession, project: uuid.UUID, analyser_id: int, names: Sequence[str]
) -> list[int]:
    """New machine ``social_group`` entities, each with its neutral label; their keys in the order given."""
    refs = await create_machine_entities(
        session, project, SOCIAL_GROUP, [(name, {'analyser_id': analyser_id}) for name in names]
    )
    return [ref.entity_key for ref in refs]


async def write_group_details(
    session: AsyncSession, project: uuid.UUID, rows: Sequence[Mapping[str, Any]]
) -> int:
    """Upsert ``group_details`` rows (``entity_key``, ``analyser_id`` and the columns of the model); the rows inserted
    or changed. A row that holds the same values writes nothing."""
    return await upsert_distinct(
        session,
        GroupDetail,
        [{'project_id': project, **row} for row in rows],
        key=('entity_key',),
    )
