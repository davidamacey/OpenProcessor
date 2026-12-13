"""The repeating entries of a library's calendars, read for the memories of traditions.

Every function takes a session inside ``project_tx``. An entry that repeats is stored as its occurrences, each
an entry of its own with the series id in ``recurring_event_id`` (a master that holds the rule is left out of
the listing). Both statements are served by ``ix_calendar_events_instances (source_key, recurring_event_id)
WHERE recurring_event_id IS NOT NULL``:

* ``series_page`` (statement T1): the series of enabled calendars in the index's own order, after a keyset
  position, grouped without a sort.
* ``occurrences`` (statement T2): the newest ended occurrences of a page of series, one index probe per series
  (a lateral join over ``unnest`` of the page's keys), at most ``per_series`` each.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, Text, bindparam, text

from src.domain.calendar_matching import SKIPPED_TYPES


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

type SeriesKey = tuple[int, str]
"""``(source_key, recurring_event_id)``: the series of one calendar."""


@dataclass(frozen=True)
class Occurrence:
    """One ended occurrence of a series, with the fields that make its album window and its title."""

    calendar_event_key: int
    series: SeriesKey
    summary: str
    visibility: str
    event_type: str
    person_entity_key: int | None
    start_at: dt.datetime | None
    end_at: dt.datetime | None
    start_date: dt.date | None
    end_date: dt.date | None
    time_zone: str


# row-comparison keyset kept: baselined in rls_leakproof.txt with its plan test; the range form (queries.keyset.range_after) changes the plan and needs a plan test against PostgreSQL first
_SERIES = text(
    'SELECT e.source_key, e.recurring_event_id FROM calendar_events e '
    'JOIN calendar_sources s ON s.source_key = e.source_key '
    'WHERE e.project_id = :project AND e.recurring_event_id IS NOT NULL AND s.enabled '
    'AND (CAST(:after_source AS bigint) IS NULL '
    'OR (e.source_key, e.recurring_event_id) > (CAST(:after_source AS bigint), :after_series)) '
    'GROUP BY e.source_key, e.recurring_event_id ORDER BY e.source_key, e.recurring_event_id LIMIT :limit'
)
_OCCURRENCES = text(
    'SELECT o.* FROM unnest(CAST(:sources AS bigint[]), CAST(:series AS text[])) AS t(source_key, series_id) '
    'CROSS JOIN LATERAL ('
    'SELECT e.calendar_event_key, e.source_key, e.recurring_event_id, e.summary, e.visibility, e.event_type, '
    'e.person_entity_key, e.start_at, e.end_at, e.start_date, e.end_date, e.time_zone '
    'FROM calendar_events e WHERE e.source_key = t.source_key AND e.recurring_event_id = t.series_id '
    "AND e.project_id = :project AND e.status != 'cancelled' AND e.event_type <> ALL(:skipped) "
    'AND ((e.start_at IS NOT NULL AND COALESCE(e.end_at, e.start_at) < :before_at) '
    'OR (e.start_date IS NOT NULL AND COALESCE(e.end_date, e.start_date + 1) <= :before_date)) '
    'ORDER BY COALESCE(CAST(e.start_at AS date), e.start_date) DESC, e.calendar_event_key DESC LIMIT :per_series'
    ') o'
).bindparams(
    bindparam('sources', type_=ARRAY(BigInteger())),
    bindparam('series', type_=ARRAY(Text())),
    bindparam('skipped', type_=ARRAY(Text())),
)


async def series_page(
    session: AsyncSession, project: uuid.UUID, after: SeriesKey | None, limit: int
) -> list[SeriesKey]:
    """The next ``limit`` series of enabled calendars after ``after`` (``None``: from the first)."""
    rows = await session.execute(
        _SERIES,
        {
            'project': project,
            'after_source': None if after is None else after[0],
            'after_series': '' if after is None else after[1],
            'limit': limit,
        },
    )
    return [(int(r.source_key), str(r.recurring_event_id)) for r in rows]


async def occurrences(
    session: AsyncSession,
    project: uuid.UUID,
    series: Sequence[SeriesKey],
    *,
    before_at: dt.datetime,
    before_date: dt.date,
    per_series: int,
) -> dict[SeriesKey, list[Occurrence]]:
    """The newest ``per_series`` occurrences of each series that ended before ``before_at`` (a timed entry)
    or on or before ``before_date`` (an all-day entry, whose end date is exclusive), newest first; a
    cancelled occurrence and one of a skipped type are left out."""
    if not series:
        return {}
    rows = await session.execute(
        _OCCURRENCES,
        {
            'project': project,
            'sources': [s for s, _r in series],
            'series': [r for _s, r in series],
            'skipped': sorted(SKIPPED_TYPES),
            'before_at': before_at,
            'before_date': before_date,
            'per_series': per_series,
        },
    )
    found: dict[SeriesKey, list[Occurrence]] = {key: [] for key in series}
    for r in rows:
        key = (int(r.source_key), str(r.recurring_event_id))
        found[key].append(
            Occurrence(
                int(r.calendar_event_key),
                key,
                r.summary,
                r.visibility,
                r.event_type,
                r.person_entity_key,
                r.start_at,
                r.end_at,
                r.start_date,
                r.end_date,
                r.time_zone,
            )
        )
    return found
