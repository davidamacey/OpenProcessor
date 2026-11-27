"""When the product last showed a photo and when the person last opened it (lane L-X).

``photo_exposure`` holds two times and two counters per photo, written by three writers (the featured
picks, the surfacing of a memory, the viewer's beacon) and read by the rediscover pool. It stays on the
host and goes with the photo (a cascade).

Statements and the index each uses (the plan tests are ``tests/db/test_exposure_plans.py``):

* X1, ``mark_shown`` and ``mark_opened``: one ``INSERT ... ON CONFLICT (photo_key) DO UPDATE`` for a
  deduplicated batch, arbitrated by the primary key ``pk_photo_exposure``
  (PostgreSQL 18, INSERT, "ON CONFLICT Clause": a key twice in one statement is an error, so the keys
  are deduplicated first).
* X2, ``unseen_candidates``: a series of years joined laterally to a range walk of
  ``ix_photo_state_taken (project_id, taken_local DESC NULLS LAST, photo_key DESC)`` with a probe of the
  primary key of ``photo_exposure`` per candidate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text

from src.db.repos.library_memory_reads import and_conjuncts


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

MAX_BATCH: Final = 500
"""Keys in one upsert."""
MAX_YEARS: Final = 30
"""Calendar years one rediscover read looks back over."""

_UPSERT: Final = (
    'INSERT INTO photo_exposure (photo_key, project_id, {at}, {count}) '
    'SELECT k, :project, :now, 1 FROM unnest(CAST(:keys AS bigint[])) AS k '
    'ON CONFLICT (photo_key) DO UPDATE SET {count} = photo_exposure.{count} + 1, '
    '{at} = GREATEST(photo_exposure.{at}, EXCLUDED.{at})'
)

_UNSEEN: Final = (
    'SELECT c.photo_key FROM generate_series(CAST(:first_year AS int), CAST(:last_year AS int)) AS y(year) '
    'CROSS JOIN LATERAL ('
    'SELECT s.photo_key, s.taken_local FROM photo_state s '
    'LEFT JOIN photo_exposure x ON x.photo_key = s.photo_key '
    'WHERE s.project_id = :project '
    'AND s.taken_local >= make_timestamp(y.year, 1, 1, 0, 0, 0) '
    'AND s.taken_local < LEAST(make_timestamp(y.year + 1, 1, 1, 0, 0, 0), :before)'
    '{conjuncts} '
    "AND (x.photo_key IS NULL OR COALESCE(GREATEST(x.last_shown_at, x.last_opened_at), '-infinity') "
    '< :cutoff) '
    'ORDER BY s.taken_local DESC, s.photo_key DESC LIMIT :per_year) AS c '
    'ORDER BY y.year DESC, c.taken_local DESC, c.photo_key DESC'
)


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
    return int(getattr(result, 'rowcount', 0) or 0)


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
    sql = _UNSEEN.format(conjuncts=and_conjuncts(where))  # nosec B608  constant fragments; values are bound
    rows = await session.execute(
        text(sql),
        {
            **params,
            'project': project,
            'before': before,
            'cutoff': cutoff,
            'per_year': per_year,
            'first_year': max(before.year - years + 1, 1),
            'last_year': before.year,
        },
    )
    return [int(k) for k in rows.scalars()]
