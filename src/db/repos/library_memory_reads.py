"""Reads of the memories engine: which photos are eligible, the candidates' photo sets, and the facts a
choice reads. Every function takes a session already inside ``project_tx`` and the eligibility
conjuncts of :mod:`src.services.library.memories.eligibility` (``where`` over ``photo_state s`` with
their bound ``params``), so no statement here decides eligibility itself.

Statements and the index each uses (the plan tests are ``tests/db/test_memory_plans.py``):

* ``eligible_counts``, ``utility_counts`` and ``eligible_members``: ``membership_state`` by ``entity_key`` (its primary key, or
  the partial index ``ix_membership_state_weight``, which leads with it and carries ``subject_kind =
  'photo'``), then ``photo_state`` primary key.
* ``eligible_among``: the ``photo_state`` primary key (a timeline's or a render's photos by key), with the
  primary key of ``membership_state`` probed per photo when it is read as one memory's members.
* ``photos_in_ranges`` and ``month_counts``: ``ix_photo_state_taken (project_id, taken_local DESC, ...)``.
* ``taken_bounds``: the same index, read as a min and a max.
* ``taken_years``: the ``photo_state`` primary key (the photos of a pool by key).
* ``event_rows``: ``ix_event_details_range`` (project, newest start first, keyset), or the project's
  events read and sorted when a page holds all of them; ``median_event_size`` reads every event once.
* ``arrived_after``: the primary key of ``photos`` (a pool's photos by key).
* ``face_traits``: the primary key of ``photo_face_traits`` (``photo_key``).
* ``photo_facts``, ``photo_weights``, ``people_of_photos``: primary keys of ``photos``, ``photo_state``
  (``photo_weights`` may read ``ix_photo_state_added``, ``(project_id, photo_key)``, the same lookup),
  ``photo_signals`` and ``ix_faces_photo_key`` with the primary key of ``face_state``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.queries.library_filter.utility import UTILITY_EVIDENCE_SQL


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

OWNING = ('assigned', 'confirmed')


NOT_ABOUT_EXCLUDED = (
    'AND NOT EXISTS (SELECT 1 FROM entity_relations a WHERE a.project_id = :project '
    "AND a.relation = 'about' AND a.src_key = d.entity_key "
    'AND (a.dst_key = ANY(CAST(:excluded_persons AS bigint[])) '
    "OR EXISTS (SELECT 1 FROM entity_relations g WHERE g.project_id = :project AND g.relation = 'member' "
    'AND g.src_key = a.dst_key AND g.dst_key = ANY(CAST(:excluded_persons AS bigint[])))))'
)
"""The one anti-join of every memory list and pick (``knowledge_graph_plan.md`` section 11, rule 3): a memory is not
served when it is about a person a ``block`` or ``hide`` rule keeps out, or about a group with one among its members.
Appended to a ``WHERE`` over ``memory_details d`` with the bound values ``project`` and ``excluded_persons``; the
``about`` rows are the primary key's prefix (the memory, the relation), and the members of a group its prefix too."""


def and_conjuncts(where: Sequence[str]) -> str:
    """The eligibility conjuncts as `` AND a AND b`` to append to a ``WHERE``; every statement of the
    memories engine joins them this one way."""
    return ''.join(f' AND {w}' for w in where)


@dataclass(frozen=True)
class EventRow:
    entity_key: int
    kind: str
    start_local: dt.datetime
    end_local: dt.datetime
    photo_count: int
    place_label: str | None
    away_from_home: bool
    parent_trip_key: int | None


@dataclass(frozen=True)
class PhotoFacts:
    photo_key: int
    taken_local: dt.datetime
    favourite: bool
    picked: bool
    sharpness: float | None
    exposure: float | None
    width: int | None
    height: int | None


@dataclass(frozen=True)
class PersonInPhoto:
    photo_key: int
    person_key: int
    name: str | None
    photo_count: int
    area: float
    x1: float
    y1: float
    x2: float
    y2: float


async def photo_weights(
    session: AsyncSession,
    project: uuid.UUID,
    weight_sql: str,
    params: Mapping[str, Any],
    keys: Sequence[int],
) -> dict[int, float]:
    """The weight of each photo as a memory's cover or key photo (``weight_sql`` of the eligibility:
    1, or less when a show-less rule covers the photo), one primary-key read of ``photo_state``."""
    if not keys:
        return {}
    sql = (
        f'SELECT s.photo_key, {weight_sql} AS weight FROM photo_state s '  # nosec B608  constant fragments; values are bound
        'WHERE s.photo_key = ANY(CAST(:keys AS bigint[])) AND s.project_id = :project'
    )
    rows = await session.execute(
        text(sql), {**params, 'keys': sorted(set(keys)), 'project': project}
    )
    return {int(r.photo_key): float(r.weight) for r in rows}


async def eligible_counts(
    session: AsyncSession,
    project: uuid.UUID,
    entity_keys: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
) -> dict[int, int]:
    """The eligible photos of each entity (an event or a trip), grouped in one statement."""
    return await _member_counts(session, project, entity_keys, where, params)


async def utility_counts(
    session: AsyncSession, project: uuid.UUID, entity_keys: Sequence[int]
) -> dict[int, int]:
    """The photos of each entity (an event or a trip) that are screenshots, documents or receipts by any evidence
    (``UTILITY_EVIDENCE_SQL``), grouped in one statement; an entity with none is left out."""
    return await _member_counts(session, project, entity_keys, (UTILITY_EVIDENCE_SQL,), {})


async def _member_counts(
    session: AsyncSession,
    project: uuid.UUID,
    entity_keys: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
) -> dict[int, int]:
    if not entity_keys:
        return {}
    sql = (
        'SELECT m.entity_key, count(*) AS n FROM membership_state m '  # nosec B608  constant fragments; values are bound
        'JOIN photo_state s ON s.photo_key = m.subject_key '
        "WHERE m.entity_key = ANY(CAST(:entities AS bigint[])) AND m.subject_kind = 'photo' "
        f'AND m.project_id = :project{and_conjuncts(where)} GROUP BY m.entity_key'
    )
    rows = await session.execute(
        text(sql), {**params, 'entities': sorted(set(entity_keys)), 'project': project}
    )
    return {r.entity_key: int(r.n) for r in rows}


async def eligible_among(
    session: AsyncSession,
    project: uuid.UUID,
    photo_keys: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
    *,
    memory_key: int | None = None,
) -> set[int]:
    """The keys of ``photo_keys`` that pass the eligibility conjuncts now: a slideshow, a timeline and
    a render keep exactly the photos a memory may hold. With ``memory_key`` the photos are read as that
    memory's members (``where`` is then the one member conjunct of the eligibility, over
    ``membership_state m``, left joined: a photo that is no member reads as a machine one)."""
    if not photo_keys:
        return set()
    join = (
        'LEFT JOIN membership_state m ON m.entity_key = :memory_key '
        "AND m.subject_kind = 'photo' AND m.subject_key = s.photo_key "
        if memory_key is not None
        else ''
    )
    sql = (
        f'SELECT s.photo_key FROM photo_state s {join}'  # nosec B608  constant fragments; values are bound
        'WHERE s.photo_key = ANY(CAST(:keys AS bigint[])) AND s.project_id = :project'
        f'{and_conjuncts(where)}'
    )
    bound = {**params, 'keys': sorted(set(photo_keys)), 'project': project}
    if memory_key is not None:
        bound['memory_key'] = memory_key
    rows = await session.execute(text(sql), bound)
    return {int(k) for k in rows.scalars()}


async def eligible_render_members(
    session: AsyncSession,
    project: uuid.UUID,
    render_keys: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
) -> dict[int, set[int]]:
    """For each render of ``render_keys`` the photos among its member rows that its memory may still hold
    (``where`` is the one member conjunct of the eligibility, over ``membership_state m`` left joined to the
    render's memory), in one statement: ``render_members`` by its primary key, ``renders`` and ``photo_state``
    by theirs, ``membership_state`` by its primary key."""
    if not render_keys:
        return {}
    sql = (
        'SELECT rm.render_key, rm.photo_key FROM render_members rm '  # nosec B608  constant fragments; values are bound
        'JOIN renders r ON r.render_key = rm.render_key '
        'JOIN photo_state s ON s.photo_key = rm.photo_key '
        'LEFT JOIN membership_state m ON m.entity_key = r.memory_entity_key '
        "AND m.subject_kind = 'photo' AND m.subject_key = rm.photo_key "
        'WHERE rm.render_key = ANY(CAST(:renders AS bigint[])) AND s.project_id = :project'
        f'{and_conjuncts(where)}'
    )
    rows = await session.execute(
        text(sql), {**params, 'renders': sorted(set(render_keys)), 'project': project}
    )
    found: dict[int, set[int]] = {}
    for r in rows:
        found.setdefault(int(r.render_key), set()).add(int(r.photo_key))
    return found


async def eligible_members(
    session: AsyncSession,
    project: uuid.UUID,
    entity_keys: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
    limit: int,
) -> list[tuple[int, int]]:
    """``(entity_key, photo_key)`` of the eligible photos of the entities, in time order, at most
    ``limit`` rows in all."""
    sql = (
        'SELECT m.entity_key, m.subject_key AS photo_key FROM membership_state m '  # nosec B608  constant fragments; values are bound
        'JOIN photo_state s ON s.photo_key = m.subject_key '
        "WHERE m.entity_key = ANY(CAST(:entities AS bigint[])) AND m.subject_kind = 'photo' "
        f'AND m.project_id = :project{and_conjuncts(where)} '
        'ORDER BY m.entity_key, s.taken_local, m.subject_key LIMIT :limit'
    )
    rows = await session.execute(
        text(sql),
        {**params, 'entities': sorted(set(entity_keys)), 'project': project, 'limit': limit},
    )
    return [(r.entity_key, r.photo_key) for r in rows]


async def photos_in_ranges(
    session: AsyncSession,
    project: uuid.UUID,
    ranges: Sequence[tuple[dt.datetime, dt.datetime]],
    where: Sequence[str],
    params: Mapping[str, Any],
    limit: int,
) -> list[int]:
    """The eligible photos taken in any half-open local range ``[lo, hi)``, oldest first, at most
    ``limit``."""
    if not ranges:
        return []
    sql = (
        'SELECT s.photo_key FROM photo_state s '  # nosec B608  constant fragments; values are bound
        'JOIN unnest(CAST(:los AS timestamp[]), CAST(:his AS timestamp[])) AS r(lo, hi) '
        'ON s.taken_local >= r.lo AND s.taken_local < r.hi '
        f'WHERE s.project_id = :project{and_conjuncts(where)} '
        'ORDER BY s.taken_local, s.photo_key LIMIT :limit'
    )
    rows = await session.execute(
        text(sql),
        {
            **params,
            'los': [lo for lo, _hi in ranges],
            'his': [hi for _lo, hi in ranges],
            'project': project,
            'limit': limit,
        },
    )
    return [int(k) for k in rows.scalars()]


async def arrived_after(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int], since: dt.datetime
) -> set[int]:
    """The photos among ``photo_keys`` that entered the library after ``since`` (``photos.created_at``):
    a saved memory's count of photos that could join it. Never decides a memory's stage."""
    if not photo_keys:
        return set()
    rows = await session.execute(
        text(
            'SELECT photo_key FROM photos WHERE project_id = :project '
            'AND photo_key = ANY(CAST(:keys AS bigint[])) AND created_at > :since'
        ),
        {'project': project, 'keys': sorted(set(photo_keys)), 'since': since},
    )
    return {int(k) for k in rows.scalars()}


async def month_counts(
    session: AsyncSession, project: uuid.UUID, where: Sequence[str], params: Mapping[str, Any]
) -> dict[tuple[int, int], int]:
    """The eligible photos of each calendar month with any, by ``(year, month)``."""
    sql = (
        "SELECT date_part('year', s.taken_local)::int AS y, date_part('month', s.taken_local)::int AS m, "  # nosec B608  constant fragments; values are bound
        'count(*) AS n FROM photo_state s '
        f'WHERE s.project_id = :project AND s.taken_local IS NOT NULL{and_conjuncts(where)} GROUP BY 1, 2'
    )
    rows = await session.execute(text(sql), {**params, 'project': project})
    return {(r.y, r.m): int(r.n) for r in rows}


async def taken_bounds(
    session: AsyncSession, project: uuid.UUID
) -> tuple[dt.datetime, dt.datetime] | None:
    """The earliest and latest local capture time of the library's photos (``None`` for none)."""
    row = (
        await session.execute(
            text(
                'SELECT min(taken_local) AS lo, max(taken_local) AS hi FROM photo_state '
                'WHERE project_id = :project AND taken_local IS NOT NULL'
            ),
            {'project': project},
        )
    ).one()
    return None if row.lo is None else (row.lo, row.hi)


async def taken_years(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> list[int]:
    """The distinct local years these photos were taken in, oldest first."""
    if not photo_keys:
        return []
    rows = await session.execute(
        text(
            "SELECT DISTINCT date_part('year', taken_local)::int AS y FROM photo_state "
            'WHERE project_id = :project AND photo_key = ANY(:keys) AND taken_local IS NOT NULL '
            'ORDER BY y'
        ),
        {'project': project, 'keys': list(photo_keys)},
    )
    return [int(y) for y in rows.scalars()]


async def event_rows(
    session: AsyncSession,
    project: uuid.UUID,
    kind: str,
    after: tuple[dt.datetime, int] | None,
    limit: int,
) -> list[EventRow]:
    """A page of events or trips (``kind``), newest first, after a keyset position."""
    # row-comparison keyset kept: baselined in rls_leakproof.txt with its plan test; the range form (queries.keyset.range_after) changes the plan and needs a plan test against PostgreSQL first
    sql = (
        'SELECT d.entity_key, e.kind, d.start_local, d.end_local, d.photo_count, d.place_label, '
        'd.away_from_home, d.parent_trip_key FROM event_details d '
        'JOIN entities e ON e.entity_key = d.entity_key '
        'WHERE d.project_id = :project AND e.kind = :kind '
        'AND (CAST(:after_start AS timestamp) IS NULL '
        'OR (d.start_local, d.entity_key) < (CAST(:after_start AS timestamp), :after_key)) '
        'ORDER BY d.start_local DESC, d.entity_key DESC LIMIT :limit'
    )
    rows = await session.execute(
        text(sql),
        {
            'project': project,
            'kind': kind,
            'after_start': None if after is None else after[0],
            'after_key': 0 if after is None else after[1],
            'limit': limit,
        },
    )
    return [EventRow(**dict(r._mapping)) for r in rows]


async def median_event_size(session: AsyncSession, project: uuid.UUID) -> float:
    """The median photo count of the library's events (0 with none)."""
    value = (
        await session.execute(
            text(
                'SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY d.photo_count) '
                'FROM event_details d JOIN entities e ON e.entity_key = d.entity_key '
                "WHERE d.project_id = :project AND e.kind = 'event'"
            ),
            {'project': project},
        )
    ).scalar_one()
    return 0.0 if value is None else float(value)


async def photo_facts(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> list[PhotoFacts]:
    """What the choice reads of each photo: time, heart, pick, sharpness, clipping, size."""
    if not photo_keys:
        return []
    rows = await session.execute(
        text(
            "SELECT s.photo_key, s.taken_local, s.favourite, s.pick = 'pick' AS picked, "
            'g.sharpness, g.exposure, p.width, p.height FROM photo_state s '
            'JOIN photos p ON p.photo_key = s.photo_key '
            'LEFT JOIN photo_signals g ON g.photo_key = s.photo_key '
            'WHERE s.photo_key = ANY(CAST(:keys AS bigint[])) AND s.project_id = :project '
            'AND s.taken_local IS NOT NULL'
        ),
        {'keys': sorted(set(photo_keys)), 'project': project},
    )
    return [PhotoFacts(**dict(r._mapping)) for r in rows]


@dataclass(frozen=True)
class FaceTraits:
    """The counts of a photo's main faces (``photo_face_traits``): judged, with closed eyes, smiling."""

    photo_key: int
    judged_faces: int
    closed_faces: int
    smiling_faces: int


async def face_traits(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> list[FaceTraits]:
    """The expression counts of the photos that have a row (the expressions stage ran), one primary-key read of
    ``photo_face_traits``. Called only while the library serves expressions
    (:func:`src.services.library.expressions_access.served`): with faces off or covered nothing is read."""
    if not photo_keys:
        return []
    rows = await session.execute(
        text(
            'SELECT t.photo_key, t.judged_faces, t.closed_faces, t.smiling_faces FROM photo_face_traits t '
            'WHERE t.photo_key = ANY(CAST(:keys AS bigint[])) AND t.project_id = :project'
        ),
        {'keys': sorted(set(photo_keys)), 'project': project},
    )
    return [FaceTraits(**dict(r._mapping)) for r in rows]


async def people_of_photos(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> list[PersonInPhoto]:
    """The people the faces of the photos belong to (``assigned`` or ``confirmed`` faces only), with the
    person's name, photo count and the face's area as a fraction of the photo."""
    if not photo_keys:
        return []
    rows = await session.execute(
        text(
            'SELECT f.photo_key, fs.person_entity_key AS person_key, es.name, '
            'es.member_count AS photo_count, '
            '(f.bbox[3] - f.bbox[1]) * (f.bbox[4] - f.bbox[2]) AS area, '
            'f.bbox[1] AS x1, f.bbox[2] AS y1, f.bbox[3] AS x2, f.bbox[4] AS y2 FROM faces f '
            'JOIN face_state fs ON fs.face_key = f.face_key AND fs.person_state = ANY(:owning) '
            'JOIN entity_state es ON es.entity_key = fs.person_entity_key '
            'WHERE f.photo_key = ANY(CAST(:keys AS bigint[])) AND f.project_id = :project'
        ),
        {'keys': sorted(set(photo_keys)), 'project': project, 'owning': list(OWNING)},
    )
    return [PersonInPhoto(**dict(r._mapping)) for r in rows]
