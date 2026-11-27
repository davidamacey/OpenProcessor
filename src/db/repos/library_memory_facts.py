"""The facts of a month or a year: four grouped statements over the eligible photos of one range.

Every statement reads ``photo_state s`` in the half-open local range ``[lo, hi)`` through the eligibility
conjuncts of :mod:`src.services.library.memories.eligibility`, so a hidden photo, a blocked person's photo or
a receipt is in no count. Every function takes a session already inside ``project_tx``. Each count is a plain
``GROUP BY`` over the rows the range keeps (PostgreSQL 18 tutorial, "Aggregate Functions" and the ``GROUP BY``
clause of ``SELECT``), never a stored number.

Statements and the index each uses (the plan tests are ``tests/db/test_memory_facts_plans.py``):

* ``days_of_range`` (F1): ``ix_photo_state_taken (project_id, taken_local DESC, ...)`` for the range, grouped by
  ``date_trunc('day', taken_local)``, the local day (``taken_local`` is a timestamp without zone).
* ``top_people`` (F2): the same range, then ``ix_faces_photo_key`` and the primary keys of ``face_state``,
  ``entity_state`` and ``entities``.
* ``top_places`` (F3): the same range, then the primary key of ``photo_places``; the statement is the places
  screen's own (:func:`~src.db.repos.library_place_reads.places_sql`), so a place is grouped and named as that
  screen does.
* ``trips_in_range`` (F4): ``ix_event_details_range (project_id, start_local DESC, entity_key DESC)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.repos.library_memory_reads import OWNING, and_conjuncts
from src.db.repos.library_place_reads import PlaceGroup, places_sql


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

TOP = 3
MAX_FACES = 1_000
"""The people and the places a period names."""
_RANGE = 's.project_id = :project AND s.taken_local >= :lo AND s.taken_local < :hi'


@dataclass(frozen=True)
class DayCount:
    day: dt.date
    n: int


@dataclass(frozen=True)
class PersonCount:
    entity_id: uuid.UUID
    name: str
    n: int


@dataclass(frozen=True)
class TripSummary:
    count: int
    title: str | None
    """The title of the longest trip (its first day, then its key, break a tie); ``None`` when unnamed."""


def _bound(
    project: uuid.UUID,
    lo: dt.datetime,
    hi: dt.datetime,
    params: Mapping[str, Any],
    **more: Any,
) -> dict[str, Any]:
    return {**params, 'project': project, 'lo': lo, 'hi': hi, **more}


async def days_of_range(
    session: AsyncSession,
    project: uuid.UUID,
    lo: dt.datetime,
    hi: dt.datetime,
    where: Sequence[str],
    params: Mapping[str, Any],
) -> list[DayCount]:
    """The eligible photos of each local day of the range that has any, oldest day first (at most one
    row per day of the range: 366)."""
    sql = (
        "SELECT date_trunc('day', s.taken_local)::date AS day, count(*) AS n "  # nosec B608  constant fragments; values are bound
        f'FROM photo_state s WHERE {_RANGE}{and_conjuncts(where)} GROUP BY 1 ORDER BY 1'
    )
    rows = await session.execute(text(sql), _bound(project, lo, hi, params))
    return [DayCount(r.day, int(r.n)) for r in rows]


async def top_people(
    session: AsyncSession,
    project: uuid.UUID,
    lo: dt.datetime,
    hi: dt.datetime,
    where: Sequence[str],
    params: Mapping[str, Any],
) -> list[PersonCount]:
    """The named, live, visible people on the most eligible photos of the range (a photo counts once for
    a person however many of their faces it holds), most photos first, at most :data:`TOP`."""
    # The photos of the range are read first (MATERIALIZED, PostgreSQL 18 "WITH Queries"), then each photo's
    # faces are probed by ix_faces_photo_key and the primary key of face_state in a LATERAL subquery. The
    # LIMIT keeps the planner from pulling the subquery up into a join it would run as a pass over the whole of
    # face_state (a month holds a small part of a library's faces); no photo holds MAX_FACES faces.
    sql = (
        'WITH p AS MATERIALIZED (SELECT s.photo_key FROM photo_state s '  # nosec B608  constant fragments; values are bound
        f'WHERE {_RANGE}{and_conjuncts(where)}) '
        'SELECT en.entity_id, es.name, count(DISTINCT p.photo_key) AS n '
        'FROM p CROSS JOIN LATERAL (SELECT fs.person_entity_key FROM faces f '
        'JOIN face_state fs ON fs.face_key = f.face_key AND fs.person_state = ANY(:owning) '
        'WHERE f.photo_key = p.photo_key LIMIT :max_faces) pf '
        'JOIN entity_state es ON es.entity_key = pf.person_entity_key '
        'JOIN entities en ON en.entity_key = es.entity_key '
        "WHERE es.kind = 'person' AND es.name IS NOT NULL AND es.merged_into IS NULL AND NOT es.hidden "
        'GROUP BY en.entity_id, es.name, es.entity_key '
        'ORDER BY n DESC, es.name, es.entity_key LIMIT :top'
    )
    rows = await session.execute(
        text(sql),
        _bound(project, lo, hi, params, owning=list(OWNING), top=TOP, max_faces=MAX_FACES),
    )
    return [PersonCount(r.entity_id, r.name, int(r.n)) for r in rows]


async def top_places(
    session: AsyncSession,
    project: uuid.UUID,
    lo: dt.datetime,
    hi: dt.datetime,
    where: Sequence[str],
    params: Mapping[str, Any],
) -> list[PlaceGroup]:
    """The towns with the most eligible photos of the range, as the places screen groups and names them
    (``locality:<id>``). The caller skips this under the location policy ``drop``."""
    sql = places_sql('locality', [_RANGE, *where], parent=None, after=False)
    rows = await session.execute(text(sql), _bound(project, lo, hi, params, place_limit=TOP))
    return [PlaceGroup(r.key, r.n, r.cover, r.name, r.groups) for r in rows]


async def trips_in_range(
    session: AsyncSession, project: uuid.UUID, lo: dt.datetime, hi: dt.datetime
) -> TripSummary:
    """The trips whose whole span lies in the range: how many, and the title of the longest. The start is
    bounded on both sides so ``ix_event_details_range`` reads only the range, not everything newer."""
    rows = await session.execute(
        text(
            'SELECT count(*) OVER () AS n, es.name FROM event_details d '
            'JOIN entities e ON e.entity_key = d.entity_key '
            'LEFT JOIN entity_state es ON es.entity_key = d.entity_key '
            "WHERE d.project_id = :project AND e.kind = 'trip' "
            'AND d.start_local >= :lo AND d.start_local < :hi AND d.end_local < :hi '
            'ORDER BY d.end_local - d.start_local DESC, d.entity_key LIMIT 1'
        ),
        {'project': project, 'lo': lo, 'hi': hi},
    )
    row = rows.one_or_none()
    return TripSummary(0, None) if row is None else TripSummary(int(row.n), row.name)
