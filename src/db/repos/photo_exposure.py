"""When the product last showed a photo and when the person last opened it (lane L-X).

``photo_exposure`` holds two times and two counters per photo, written by three writers (the featured
picks, the surfacing of a memory, the viewer's beacon) and read by the rediscover pool. It stays on the
host and goes with the photo (a cascade).

Statements and the index each uses (the plan tests are ``tests/db/test_exposure_plans.py``):

* X1, ``mark_shown`` and ``mark_opened``: one ``INSERT ... ON CONFLICT (photo_key) DO UPDATE`` for a
  deduplicated batch, arbitrated by the primary key ``pk_photo_exposure``
  (PostgreSQL 18, INSERT, "ON CONFLICT Clause": a key twice in one statement is an error, so the keys
  are deduplicated first).
* X2, ``unseen_candidates``: a series of year ranges joined laterally to a range walk of
  ``ix_photo_state_taken (project_id, taken_local DESC NULLS LAST, photo_key DESC)`` with a probe of the
  primary key of ``photo_exposure`` per candidate. The ranges are computed in Python and bound as
  ``unnest`` arrays: ``make_timestamp`` and ``LEAST`` are not leakproof, so under row-level security
  (the app role) PostgreSQL does not let a qual built on them become an index condition before the
  policy's own quals (CREATE POLICY, CREATE FUNCTION ``LEAKPROOF``, "Rules and Privileges" on security
  barriers); a plain timestamp comparison against a column is leakproof and stays one.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text

from src.db.repos.library_memory_reads import and_conjuncts
from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

MAX_BATCH: Final = 500
"""Keys in one upsert."""
MAX_YEARS: Final = 30
"""Calendar years one rediscover read looks back over."""

# upsert kept as written: a counter and a GREATEST of the stored and the new time
_UPSERT: Final = (
    'INSERT INTO photo_exposure (photo_key, project_id, {at}, {count}) '
    'SELECT k, :project, :now, 1 FROM unnest(CAST(:keys AS bigint[])) AS k '
    'ON CONFLICT (photo_key) DO UPDATE SET {count} = photo_exposure.{count} + 1, '
    '{at} = GREATEST(photo_exposure.{at}, EXCLUDED.{at})'
)

_UNSEEN: Final = (
    'SELECT c.photo_key FROM unnest(CAST(:lo AS timestamp[]), CAST(:hi AS timestamp[])) AS y(lo, hi) '
    'CROSS JOIN LATERAL ('
    'SELECT s.photo_key, s.taken_local FROM photo_state s '
    'LEFT JOIN photo_exposure x ON x.photo_key = s.photo_key '
    'WHERE s.project_id = :project '
    'AND s.taken_local >= y.lo AND s.taken_local < y.hi'
    '{conjuncts} '
    "AND (x.photo_key IS NULL OR COALESCE(GREATEST(x.last_shown_at, x.last_opened_at), '-infinity') "
    '< :cutoff) '
    'ORDER BY s.taken_local DESC, s.photo_key DESC LIMIT :per_year) AS c '
    'ORDER BY y.lo DESC, c.taken_local DESC, c.photo_key DESC'
)


def year_bounds(before: dt.datetime, years: int) -> list[tuple[dt.datetime, dt.datetime]]:
    """The ``[lo, hi)`` range of each of the ``years`` calendar years counted back from the year of
    ``before`` (not before year 1), newest first; ``hi`` is the start of the next year, capped at ``before``."""

    def start(year: int) -> dt.datetime:
        return before.replace(year=year, month=1, day=1, hour=0, minute=0, second=0, microsecond=0)

    last = before.year
    return [
        (start(year), before if year >= dt.MAXYEAR else min(start(year + 1), before))
        for year in range(last, max(last - years, 0), -1)
    ]


async def _mark(
    session: AsyncSession,
    project: uuid.UUID,
    photo_keys: Sequence[int],
    now: dt.datetime,
    *,
    at: str,
    count: str,
) -> int:
    keys = sorted(set(photo_keys))
    if not keys:
        return 0
    if len(keys) > MAX_BATCH:
        msg = f'{len(keys)} photos in one exposure write; at most {MAX_BATCH}'
        raise ValueError(msg)
    result = await session.execute(
        text(_UPSERT.format(at=at, count=count)),
        {'project': project, 'now': now, 'keys': keys},
    )
    return rows_affected(result)


async def mark_shown(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int], now: dt.datetime
) -> int:
    """The product showed these photos: a first row, or one more in ``shown_count`` and the later of the
    stored and the new ``last_shown_at``. A key twice counts once. The caller holds the photos' locks
    (a photo erased meanwhile would fail the foreign key). Rows written."""
    return await _mark(session, project, photo_keys, now, at='last_shown_at', count='shown_count')


async def mark_opened(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int], now: dt.datetime
) -> int:
    """The person opened these photos: the same upsert over ``last_opened_at`` and ``opened_count``."""
    return await _mark(session, project, photo_keys, now, at='last_opened_at', count='opened_count')


async def unseen_candidates(
    session: AsyncSession,
    project: uuid.UUID,
    before: dt.datetime,
    cutoff: dt.datetime,
    where: Sequence[str],
    params: Mapping[str, Any],
    per_year: int,
    years: int,
) -> list[int]:
    """Per calendar year before ``before`` (local time; at most ``years`` of them, counted back from the
    year of ``before``, never more than 30) the newest ``per_year`` photos that pass the eligibility
    conjuncts ``where`` and were neither shown nor opened since ``cutoff``. Newest year first, newest
    photo first inside a year."""
    years = min(years, MAX_YEARS)
    if years < 1 or per_year < 1:
        return []
    bounds = year_bounds(before, years)
    sql = _UNSEEN.format(conjuncts=and_conjuncts(where))  # nosec B608  constant fragments; values are bound
    rows = await session.execute(
        text(sql),
        {
            **params,
            'project': project,
            'lo': [lo for lo, _ in bounds],
            'hi': [hi for _, hi in bounds],
            'cutoff': cutoff,
            'per_year': per_year,
        },
    )
    return [int(k) for k in rows.scalars()]
