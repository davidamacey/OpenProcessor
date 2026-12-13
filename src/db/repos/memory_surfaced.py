"""The memories shown on a day (``memory_surfaced``) and what the daily pick reads to choose them.

Every function takes a session inside ``project_tx``. A row is written once and never changed by a re-run
(``ON CONFLICT DO NOTHING``, PostgreSQL 18, INSERT, "ON CONFLICT Clause"); the one later write is the
person's open (:func:`mark_opened`). The clean-up of the catalogue reads these rows to keep what was shown
(``library_memory_writes.DELETE_CLEANABLE_SQL``).

Statements and the index each uses (the plan tests are ``tests/db/test_memories8_plans.py``):

* T1, ``picks_of_days``: the primary key ``(project_id, surfaced_on, entity_key)``, a range of the days.
* T2, ``recent_picks``: the same primary key, ``surfaced_on`` greater than a day, for the keys shown lately.
* T3, ``last_surfaced``: ``ix_memory_surfaced_entity (entity_key, surfaced_on DESC)``, one probe per key.
* ``candidate_page``: ``ix_memory_details_period`` (project, newest period first, keyset), the primary key of
  ``entity_state``, a probe of ``membership_state`` by entity per memory (``LIMIT 1``) so a memory with no
  eligible photo is not a candidate, and a probe of the memory's ``about`` rows (the primary key of
  ``entity_relations``) so a memory about an excluded person is not.
* ``photo_sets``: the primary key of ``memory_member_details`` (it leads with ``entity_key``).
* ``insert_picks``: the primary key of ``memory_surfaced``. ``mark_opened``: ``uq_entities_entity_id``, then
  the primary key of ``memory_surfaced``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text

from src.config.advisory_locks import LIBRARY_TODAY_PICK
from src.db.repos.library_memory_reads import NOT_ABOUT_EXCLUDED, and_conjuncts
from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Collection, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

CANDIDATE_PAGE: Final = 500
"""Memories read per page of the pick's walk over the catalogue."""

_LOCK: Final = text(
    f'SELECT pg_advisory_xact_lock({LIBRARY_TODAY_PICK}, hashtext(CAST(:project AS text)))'  # nosec B608  an int constant
)
PICKS_OF_DAYS_SQL: Final = text(
    'SELECT s.surfaced_on, s.entity_key, s.slot, s.reason, s.years FROM memory_surfaced s '
    'WHERE s.project_id = :project AND s.surfaced_on = ANY(CAST(:days AS date[])) '
    'ORDER BY s.surfaced_on DESC, s.slot'
)
RECENT_SQL: Final = text(
    'SELECT s.entity_key FROM memory_surfaced s WHERE s.project_id = :project AND s.surfaced_on > :since'
)
LAST_SURFACED_SQL: Final = text(
    'SELECT s.entity_key, max(s.surfaced_on) AS last_on FROM memory_surfaced s '
    'WHERE s.project_id = :project AND s.entity_key = ANY(CAST(:keys AS bigint[])) GROUP BY s.entity_key'
)
PHOTO_SETS_SQL: Final = text(
    'SELECT m.entity_key, m.photo_key FROM memory_member_details m '
    'WHERE m.project_id = :project AND m.entity_key = ANY(CAST(:keys AS bigint[]))'
)
INSERT_SQL: Final = text(
    'INSERT INTO memory_surfaced (project_id, surfaced_on, entity_key, slot, reason, years) '
    'SELECT :project, :day, t.k, t.slot, t.reason, t.years FROM unnest(CAST(:keys AS bigint[]), '
    'CAST(:slots AS smallint[]), CAST(:reasons AS text[]), CAST(:years AS smallint[])) '
    'AS t(k, slot, reason, years) ON CONFLICT (project_id, surfaced_on, entity_key) DO NOTHING'
)
OPENED_SQL: Final = text(
    'UPDATE memory_surfaced s SET opened_at = :now FROM entities e '
    'WHERE e.project_id = :project AND e.entity_id = :memory_id AND s.project_id = :project '
    'AND s.entity_key = e.entity_key AND s.surfaced_on = :day AND s.opened_at IS NULL'
)


@dataclass(frozen=True)
class Pick:
    """A memory shown on a day: its place, the reason, and the years back when the reason has them."""

    surfaced_on: dt.date
    entity_key: int
    slot: int
    reason: str
    years: int | None


@dataclass(frozen=True)
class CandidateRow:
    """A memory the pick may choose: ready, not dismissed, with an eligible photo now."""

    entity_key: int
    kind: str
    period_start: dt.date
    period_end: dt.date
    stage: str
    state: str
    score_terms: Mapping[str, float] | None


def candidate_sql(where: Sequence[str]) -> str:
    """The statement of :func:`candidate_page` with the eligibility conjuncts ``where`` joined in."""
    # row-comparison keyset kept: baselined in rls_leakproof.txt with its plan test; the range form (queries.keyset.range_after) changes the plan and needs a plan test against PostgreSQL first
    return (
        'SELECT d.entity_key, d.kind, d.period_start, d.period_end, d.stage, es.state, d.score_terms '  # nosec B608  constant fragments; values are bound
        'FROM memory_details d JOIN entity_state es ON es.entity_key = d.entity_key '
        "AND es.project_id = :project AND es.kind = 'memory' "
        'JOIN LATERAL (SELECT 1 FROM membership_state m JOIN photo_state s ON s.photo_key = m.subject_key '
        "WHERE m.entity_key = d.entity_key AND m.project_id = :project AND m.subject_kind = 'photo'"
        f'{and_conjuncts(where)} LIMIT 1) shown ON true '
        "WHERE d.project_id = :project AND d.stage = 'ready' AND es.state <> 'dismissed' "
        'AND d.entity_key <> ALL(CAST(:excluded AS bigint[])) '
        f'{NOT_ABOUT_EXCLUDED} '
        'AND (CAST(:after_start AS date) IS NULL '
        'OR (d.period_start, d.entity_key) < (CAST(:after_start AS date), :after_key)) '
        'ORDER BY d.period_start DESC, d.entity_key DESC LIMIT :limit'
    )


async def lock_day(session: AsyncSession, project: uuid.UUID) -> None:
    """Take the pick's advisory lock for the library until the transaction ends, so two pickers never
    choose a day at once (the second waits, then finds the first's rows)."""
    await session.execute(_LOCK, {'project': project})


async def picks_of_days(
    session: AsyncSession, project: uuid.UUID, days: Sequence[dt.date]
) -> list[Pick]:
    """The picks of ``days`` (statement T1), the latest day first and each day in slot order."""
    rows = await session.execute(PICKS_OF_DAYS_SQL, {'project': project, 'days': list(days)})
    return [Pick(r.surfaced_on, int(r.entity_key), int(r.slot), r.reason, r.years) for r in rows]


async def recent_picks(session: AsyncSession, project: uuid.UUID, since: dt.date) -> set[int]:
    """The memories shown on a day after ``since`` (statement T2)."""
    rows = await session.execute(RECENT_SQL, {'project': project, 'since': since})
    return {int(r.entity_key) for r in rows}


async def last_surfaced(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> dict[int, dt.date]:
    """The day each of ``keys`` was last shown (statement T3); a memory never shown is absent."""
    if not keys:
        return {}
    rows = await session.execute(LAST_SURFACED_SQL, {'project': project, 'keys': sorted(set(keys))})
    return {int(r.entity_key): r.last_on for r in rows}


async def candidate_page(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    excluded: Sequence[int],
    excluded_persons: Collection[int],
    where: Sequence[str],
    params: Mapping[str, Any],
    after: tuple[dt.date, int] | None,
) -> list[CandidateRow]:
    """A page of at most :data:`CANDIDATE_PAGE` memories the pick may choose, newest period first, after a
    keyset position; ``excluded`` are the memories shown lately and ``excluded_persons`` the persons no memory
    about them (or about a group with one of them) may be picked for."""
    rows = await session.execute(
        text(candidate_sql(where)),
        {
            **params,
            'project': project,
            'excluded': sorted(set(excluded)),
            'excluded_persons': sorted(set(excluded_persons)),
            'after_start': None if after is None else after[0],
            'after_key': 0 if after is None else after[1],
            'limit': CANDIDATE_PAGE,
        },
    )
    return [CandidateRow(**dict(r._mapping)) for r in rows]


async def photo_sets(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> dict[int, frozenset[int]]:
    """The photos the generator chose for each memory of ``keys`` (a memory with none is absent)."""
    if not keys:
        return {}
    rows = await session.execute(PHOTO_SETS_SQL, {'project': project, 'keys': sorted(set(keys))})
    found: dict[int, set[int]] = {}
    for r in rows:
        found.setdefault(int(r.entity_key), set()).add(int(r.photo_key))
    return {k: frozenset(v) for k, v in found.items()}


async def insert_picks(
    session: AsyncSession, project: uuid.UUID, day: dt.date, picks: Sequence[Pick]
) -> int:
    """Write the picks of ``day``; a memory already written for the day keeps its row. Rows written."""
    if not picks:
        return 0
    result = await session.execute(
        INSERT_SQL,
        {
            'project': project,
            'day': day,
            'keys': [p.entity_key for p in picks],
            'slots': [p.slot for p in picks],
            'reasons': [p.reason for p in picks],
            'years': [p.years for p in picks],
        },
    )
    return rows_affected(result)


async def mark_opened(
    session: AsyncSession, project: uuid.UUID, memory_id: uuid.UUID, day: dt.date, now: dt.datetime
) -> bool:
    """Set ``opened_at`` on the row of the memory with this wire id for ``day``, if there is one and it was
    not opened yet; whether a row changed."""
    result = await session.execute(
        OPENED_SQL, {'project': project, 'memory_id': memory_id, 'day': day, 'now': now}
    )
    return bool(rows_affected(result))
